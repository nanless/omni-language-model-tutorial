#!/usr/bin/env python3
"""Manifest-driven A4 tagged PDF monograph builder using offline MathJax 3.2.2 SVG + Chrome + pypdf.

Usage (from repository root):
    .venv/bin/python scripts/build_pdf.py --build-date 2026-12-25
    .venv/bin/python scripts/build_pdf.py --html-only --build-date 2026-12-25
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import html as html_lib
from html import escape, unescape
from html.parser import HTMLParser
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit
from xml.sax.saxutils import escape as xml_escape

from fontTools.ttLib import TTFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    ByteStringObject,
    ContentStream,
    DecodedStreamObject,
    DictionaryObject,
    Fit,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    TextStringObject,
    read_object,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    HTML_TAG_RE,
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    protect_code,
    restore_code,
    shield_math,
    unshield_math,
    validate_url_schemes,
)
from scripts.shared_content_render import (
    ALT_SUBFIG_EN_RE,
    ALT_SUBFIG_ZH_RE,
    EXERCISE_H4_RE,
    FIG_NUM_IN_SRC_RE,
    ID_ATTR_RE,
    IMG_ALT_RE,
    IMG_SRC_RE,
    STANDALONE_IMG_P_RE,
    anchor_numbered_equations,
    enhance_callouts,
    enhance_details,
    expand_ecosystem_slices,
    extract_svg_figure_keys,
    link_equation_references,
    link_figure_references,
    render_markdown,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import (
    active_architecture,
    active_volume_keys,
    authored_chapters,
    authored_exercise_docs,
    authored_labs,
    authored_research,
    edition_cutoff_date,
    exercise_doc_path,
    is_v3_active,
    is_v3_or_v4_active,
    load_manifest,
    pdf_delivery_mode,
    pdf_manifest_digest_bytes,
    pdf_volumes,
    quality_floors,
    retired_lab_redirects,
    v3_architecture,
    volume_pdf_gates,
    workflow_stage,
)
from scripts.pdf_input_identity import (
    PDFInputIdentity,
    html_input_identity,
    require_unchanged_pdf_input,
    verify_canonical_html_input,
)
from scripts.pdf_optimize import (
    compress_pdf_page_streams_losslessly,
    deduplicate_pdf_vector_glyphs,
    pdf_content_bytes_losslessly,
    preserve_pdf_float_values,
    recompress_pdf_images_losslessly,
    write_pdf_with_object_streams,
)

SRC = ROOT / "chapters"
OUT = ROOT / "dist"
MATHJAX_DIR = ROOT / "scripts" / "vendor" / "mathjax-3.2.2"
MATHJAX_SCRIPT = MATHJAX_DIR / "tex-svg.js"
PDF_MATH_SCRIPT = ROOT / "scripts" / "pdf_math.js"
INLINE_LAYOUT_SCRIPT = ROOT / "scripts" / "inline_layout.js"
MATHJAX_FONT_DIR = MATHJAX_DIR / "output" / "chtml" / "fonts" / "woff-v2"
MATHJAX_METRICS_FONT = MATHJAX_FONT_DIR / "MathJax_Math-Regular.woff"
TOC_FONT_REGULAR = MATHJAX_FONT_DIR / "MathJax_SansSerif-Regular.woff"
TOC_FONT_BOLD = MATHJAX_FONT_DIR / "MathJax_SansSerif-Bold.woff"

REPO_HOME_URL = "https://github.com/nanless/omni-language-model-tutorial"
REPO_BLOB_BASE = "https://github.com/nanless/omni-language-model-tutorial/blob/main/"
PUBLISHED_PAGES_BASE = "https://nanless.github.io/omni-language-model-tutorial/"

DEFAULT_PDF_VOLUME = "vol1_core"
THREE_VOLUME_KEYS = (
    "vol1_core",
    "vol2_frontiers_handbooks",
    "vol3_workbook_reference",
)
NINE_VOLUME_KEYS = (
    "vol0_beginner_ramp",
    "vol1_perception_asr",
    "vol2_thinker_brain",
    "vol3_duplex_agent_serving",
    "vol4_training_rl_safety",
    "vol5_datasets_benchmarks",
    "vol6_electives_gen_spatial",
    "vol7_workbook_appendices",
    "vol8_handbooks_workshops",
)
VOLUME_SHORT_ALIASES: dict[str, str] = {
    "vol0": "vol0_beginner_ramp",
    "vol1": "vol1_perception_asr",
    "vol2": "vol2_thinker_brain",
    "vol3": "vol3_duplex_agent_serving",
    "vol4": "vol4_training_rl_safety",
    "vol5": "vol5_datasets_benchmarks",
    "vol6": "vol6_electives_gen_spatial",
    "vol7": "vol7_workbook_appendices",
    "vol8": "vol8_handbooks_workshops",
    "vol9": "vol9",
    "vol10": "vol10",
    "vol11": "vol11",
}
TWELVE_VOLUME_SLUGS: tuple[str, ...] = tuple(f"vol{i}" for i in range(12))
V2_SHORT_ALIASES: dict[str, str] = {
    "vol1": "vol1_core",
    "vol2": "vol2_frontiers_handbooks",
    "vol3": "vol3_workbook_reference",
}
V3_COLLAPSE_T3_VOLUMES = frozenset({
    "vol1_perception_asr",
    "vol2_thinker_brain",
    "vol3_duplex_agent_serving",
    "vol4_training_rl_safety",
    "vol5_datasets_benchmarks",
    "vol6_electives_gen_spatial",
})
V3_FULL_EXPAND_VOLUMES = frozenset({
    "vol0_beginner_ramp",
    "vol7_workbook_appendices",
    "vol8_handbooks_workshops",
})
TWELVE_VOLUME_KEYS = (
    "vol00_beginner_ramp",
    "vol01_acoustics_codec_ssl",
    "vol02_perception_asr_speaker",
    "vol03_thinker_pretrain_flagships",
    "vol04_rl_interp_safety",
    "vol05_talker_duplex_serving_agent",
    "vol06_corpora_encyclopedia",
    "vol07_benchmarks_eval_encyclopedia",
    "vol08_electives_gen_spatial_science",
    "vol09_workbook_solutions_part1",
    "vol10_workbook_appendices",
    "vol11_engineering_handbooks_workshops",
)
VOLUME_CHOICES = (
    *THREE_VOLUME_KEYS,
    *NINE_VOLUME_KEYS,
    *TWELVE_VOLUME_KEYS,
    *tuple(VOLUME_SHORT_ALIASES.keys()),
    "all",
    "legacy",
)

VOLUME_THEME_SPECS: dict[str, dict[str, str]] = {
    # v3.0 9-volume low-saturation hardcover palette (R14-06 §3.1, WCAG AAA >= 7.0:1 on white text)
    "vol0_beginner_ramp": {
        "slug": "vol0",
        "roman": "0",
        "running_code": "Vol. 0",
        "badge_zh": "导引卷 Vol.0 · 零基础入门",
        "badge_en": "VOL. 0 · BEGINNER RAMP",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#2E5A6B",
        "accent_soft": "#EEF5F7",
        "accent_border": "#3F7488",
        "default_title_zh": "导引卷 · 声音、频谱与语音大模型入门",
        "default_title_en": "Vol.0: Getting Started with Sound, Spectrograms, and Audio LLMs",
        "range_zh": "00 ～ 00c（4 篇轻章）",
        "range_en": "00 – 00c (4 light chapters)",
        "summary_zh": "不要求信号与系统，3.5 小时建立声音、频谱与语音大模型全局直觉",
        "summary_en": "No DSP prerequisites; 3.5-hour ramp across sound, spectrograms, and audio LLMs",
    },
    "vol1_perception_asr": {
        "slug": "vol1",
        "roman": "I",
        "running_code": "Vol. I",
        "badge_zh": "第一卷 Vol.1 · 声学与识别",
        "badge_en": "VOL. I · PERCEPTION & ASR",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#1B4978",
        "accent_soft": "#EEF4FA",
        "accent_border": "#2B6CB0",
        "default_title_zh": "卷一 · 声学基础、前端门控、自监督表征、语音识别与多说话人处理",
        "default_title_en": "Vol.1: Acoustic Foundations, Front-Ends, SSL, ASR, and Multi-Speaker Processing",
        "range_zh": "Ch01 ～ Ch09",
        "range_en": "Ch01 – Ch09",
        "summary_zh": "听懂语音：前端特征、VAD、SSL 表征、流式 ASR 与多说话人分离",
        "summary_en": "Hearing speech: front-ends, VAD, SSL encoders, streaming ASR, and diarization",
    },
    "vol2_thinker_brain": {
        "slug": "vol2",
        "roman": "II",
        "running_code": "Vol. II",
        "badge_zh": "第二卷 Vol.2 · 全模态主干",
        "badge_en": "VOL. II · OMNI THINKER BRAIN",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#2D4A7C",
        "accent_soft": "#EFF2FA",
        "accent_border": "#4064A0",
        "default_title_zh": "卷二 · 通用音频理解、副语言、全模态主干架构、声学推理与可解释性",
        "default_title_en": "Vol.2: General Audio Understanding, Paralinguistics, Omni Backbones, Reasoning, and Interpretability",
        "range_zh": "Ch10 ～ Ch16",
        "range_en": "Ch10 – Ch16",
        "summary_zh": "听懂世界：通用音频、副语言情感、全模态 Thinker 主干与声学推理",
        "summary_en": "Understanding audio: paralinguistics, omni Thinker backbones, and reasoning",
    },
    "vol3_duplex_agent_serving": {
        "slug": "vol3",
        "roman": "III",
        "running_code": "Vol. III",
        "badge_zh": "第三卷 Vol.3 · 全双工与智能体",
        "badge_en": "VOL. III · DUPLEX, AGENTS & SERVING",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#1C6356",
        "accent_soft": "#EDF6F3",
        "accent_border": "#257D6D",
        "default_title_zh": "卷三 · 流式语音输出、全双工实时交互、语音智能体与流式推理服务",
        "default_title_en": "Vol.3: Streaming Speech Output, Full-Duplex Interaction, Voice Agents, and Serving",
        "range_zh": "Ch17 ～ Ch22",
        "range_en": "Ch17 – Ch22",
        "summary_zh": "开口对话：神经编解码、流式 TTS、16 步全双工、Voice Agent 与量化部署",
        "summary_en": "Speaking live: codecs, streaming TTS, full-duplex, Voice Agents, and serving",
    },
    "vol4_training_rl_safety": {
        "slug": "vol4",
        "roman": "IV",
        "running_code": "Vol. IV",
        "badge_zh": "第四卷 Vol.4 · 训练、RL 与安全",
        "badge_en": "VOL. IV · TRAINING, RL & SAFETY",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#7A4624",
        "accent_soft": "#FAF2EC",
        "accent_border": "#9A5B32",
        "default_title_zh": "卷四 · 多模态预训练、监督微调、在线强化学习与音频安全",
        "default_title_en": "Vol.4: Multimodal Pretraining, Fine-Tuning, Online RL, and Audio Safety",
        "range_zh": "Ch23 ～ Ch28",
        "range_en": "Ch23 – Ch28",
        "summary_zh": "练好与守住：数据治理、多模态预训练、500 条微调、在线音频 RL 与安全合规",
        "summary_en": "Training & safety: data pipelines, pretraining, SFT, online audio RL, and guardrails",
    },
    "vol5_datasets_benchmarks": {
        "slug": "vol5",
        "roman": "V",
        "running_code": "Vol. V",
        "badge_zh": "第五卷 Vol.5 · 语料与评测考场",
        "badge_en": "VOL. V · CORPORA & BENCHMARKS",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#5B437A",
        "accent_soft": "#F4F0FA",
        "accent_border": "#735898",
        "default_title_zh": "卷五 · 音频语料体系、评测基准与多模型难例剖析",
        "default_title_en": "Vol.5: Audio Corpora, Evaluation Benchmarks, and Multi-Model Case Studies",
        "range_zh": "Ch29 ～ Ch34",
        "range_en": "Ch29 – Ch34",
        "summary_zh": "考场标尺：269 语料基准体系、两天私有评测 MVP 与真实难例对比",
        "summary_en": "Evaluation yardsticks: 269 corpora/benchmarks, 2-day private eval MVP, and hard cases",
    },
    "vol6_electives_gen_spatial": {
        "slug": "vol6",
        "roman": "VI",
        "running_code": "Vol. VI",
        "badge_zh": "第六卷 Vol.6 · 选修前沿专题",
        "badge_en": "VOL. VI · ELECTIVES & FRONTIERS",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#3B5F47",
        "accent_soft": "#EFF5F1",
        "accent_border": "#4E7B5D",
        "default_title_zh": "卷六 · 选修扩展：声学生成模型、音乐分离与空间具身交互",
        "default_title_en": "Vol.6: Electives on Acoustic Generation, Music Separation, and Spatial Embodied Audio",
        "range_zh": "Ch35 ～ Ch37",
        "range_en": "Ch35 – Ch37",
        "summary_zh": "选修前沿：无 Tokenizer 扩散生成、音乐音效指令分离与空间具身音频",
        "summary_en": "Frontiers: tokenizer-free diffusion, music/SFX separation, and spatial embodied audio",
    },
    "vol7_workbook_appendices": {
        "slug": "vol7",
        "roman": "VII",
        "running_code": "Vol. VII",
        "badge_zh": "第七卷 Vol.7 · 题解与附录",
        "badge_en": "VOL. VII · WORKBOOK & APPENDICES",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#963B24",
        "accent_soft": "#FBF1EE",
        "accent_border": "#B84C30",
        "default_title_zh": "卷七 · 分章习题全解、系统设计案例与数学工程附录",
        "default_title_en": "Vol.7: Chapter Exercise Solutions, System Design Capstones, and Technical Appendices",
        "range_zh": "附录 A–C + 38 册题解 + 16 CAP",
        "range_en": "App. A–C + 38 Workbooks + 16 CAPs",
        "summary_zh": "案头工具书：符号与张量轴序、排障树、进阶证明与全部零 GPU 题解",
        "summary_en": "Desk reference: notation, triage trees, advanced proofs, and full zero-GPU solutions",
    },
    "vol8_handbooks_workshops": {
        "slug": "vol8",
        "roman": "VIII",
        "running_code": "Vol. VIII",
        "badge_zh": "第八卷 Vol.8 · 源码实战手册",
        "badge_en": "VOL. VIII · SOURCE HANDBOOKS",
        "kicker_zh": "全模态与语音语言模型教程 · 3.0 九册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 3.0 NINE-VOLUME SERIES",
        "accent": "#34424F",
        "accent_soft": "#F0F3F6",
        "accent_border": "#4A5D6E",
        "default_title_zh": "卷八 · 源码解析、模型配置、复现指南与实战手册",
        "default_title_en": "Vol.8: Source Code Walkthroughs, Model Configurations, Reproducibility, and Workshops",
        "range_zh": "HB-00 ～ HB-07（8 篇手册）",
        "range_en": "HB-00 – HB-07 (8 handbooks)",
        "summary_zh": "离线机房手册：单卡/多卡复现命令、HF Config 标本解析与 5 营综合实战",
        "summary_en": "Offline engineering handbook: GPU recipes, HF Config specimens, and 5 workshops",
    },
    # v4.0 12-volume additional low-saturation hardcover palettes (Vol.9..Vol.11, WCAG AAA >= 7.0:1 on white)
    "vol9": {
        "slug": "vol9",
        "roman": "IX",
        "running_code": "Vol. IX",
        "badge_zh": "第九卷 Vol.9 · 独立纯题解（上）",
        "badge_en": "VOL. IX · WORKBOOK SOLUTIONS I",
        "kicker_zh": "全模态与语音语言模型教程 · 4.0 十二册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 4.0 TWELVE-VOLUME SERIES",
        "accent": "#2D5D5C",
        "accent_soft": "#EDF5F5",
        "accent_border": "#3E7C7A",
        "default_title_zh": "卷九 · 独立纯题解（上：导引及卷一至卷四）",
        "default_title_en": "Vol.9: Standalone Exercise Solutions (Part I: Vol.0 and Vol.1–Vol.4)",
        "range_zh": "ex00 ～ ex33（题解上册）",
        "range_en": "ex00 – ex33 (Part I)",
        "summary_zh": "案头题解上册：覆盖导引卷及 Ch01 ～ Ch33 全部零 GPU 纸笔推导与数值校验题解",
        "summary_en": "Workbook Part I: complete zero-GPU analytical and numerical solutions for Vol.0 and Ch01–Ch33",
    },
    "vol10": {
        "slug": "vol10",
        "roman": "X",
        "running_code": "Vol. X",
        "badge_zh": "第十卷 Vol.10 · 题解（下）与附录",
        "badge_en": "VOL. X · WORKBOOK II & APPENDICES",
        "kicker_zh": "全模态与语音语言模型教程 · 4.0 十二册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 4.0 TWELVE-VOLUME SERIES",
        "accent": "#49467A",
        "accent_soft": "#F1F0F8",
        "accent_border": "#625E9E",
        "default_title_zh": "卷十 · 独立纯题解（下）、24 道系统设计大题与三篇技术附录",
        "default_title_en": "Vol.10: Standalone Exercise Solutions (Part II), 24 System Design Capstones, and Three Technical Appendices",
        "range_zh": "ex34 ～ ex63 + 24 CAP + 附录 A ～ C",
        "range_en": "ex34 – ex63 + 24 CAPs + App. A–C",
        "summary_zh": "案头工具全集：Ch34 ～ Ch63 题解、24 道系统设计大题与符号轴序、排障树及 T3 证明附录",
        "summary_en": "Workbook Part II & desk reference: Ch34–Ch63 solutions, 24 capstones, notation, triage trees, and T3 proofs",
    },
    "vol11": {
        "slug": "vol11",
        "roman": "XI",
        "running_code": "Vol. XI",
        "badge_zh": "第十一卷 Vol.11 · 源码实战手册",
        "badge_en": "VOL. XI · SOURCE HANDBOOKS & WORKSHOPS",
        "kicker_zh": "全模态与语音语言模型教程 · 4.0 十二册精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 4.0 TWELVE-VOLUME SERIES",
        "accent": "#6E3F4B",
        "accent_soft": "#F8EFF1",
        "accent_border": "#8D5463",
        "default_title_zh": "卷十一 · 跨模型源码精读手册、HF Config 标本与 7 座实战营",
        "default_title_en": "Vol.11: Cross-Model Source Walkthrough Handbooks, HF Config Specimens, and 7 Workshops",
        "range_zh": "HB-00 ～ HB-07（8 篇手册）",
        "range_en": "HB-00 – HB-07 (8 handbooks)",
        "summary_zh": "离线机房手册：跨模型源码精读、HF Config 标本解析、单卡/多卡复现命令与 7 座实战营",
        "summary_en": "Offline engineering handbook: cross-model source walkthroughs, HF Config specimens, GPU recipes, and 7 workshops",
    },
    # Legacy v2.0 3-volume keys preserved for Step A backward compatibility
    "vol1_core": {
        "slug": "vol1",
        "roman": "I",
        "running_code": "Vol. I",
        "badge_zh": "第一卷 · 核心精装",
        "badge_en": "VOLUME I · CORE MONOGRAPH",
        "kicker_zh": "全模态与语音语言模型教程 · 2.0 三卷精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 2.0 THREE-VOLUME SERIES",
        "accent": "#1B4978",
        "accent_soft": "#EEF4FA",
        "accent_border": "#2B6CB0",
        "default_title_zh": "第一卷 · 基础原理、全模态主干、全双工系统与工程部署",
        "default_title_en": "Volume I: Foundations, Omni Backbones, Full-Duplex Systems & Production Serving",
    },
    "vol2_frontiers_handbooks": {
        "slug": "vol2",
        "roman": "II",
        "running_code": "Vol. II",
        "badge_zh": "第二卷 · 前沿与源码手册",
        "badge_en": "VOLUME II · FRONTIERS & HANDBOOKS",
        "kicker_zh": "全模态与语音语言模型教程 · 2.0 三卷精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 2.0 THREE-VOLUME SERIES",
        "accent": "#1C6356",
        "accent_soft": "#EDF6F3",
        "accent_border": "#237263",
        "default_title_zh": "第二卷 · 前沿扩展专题与源码实战研究手册",
        "default_title_en": "Volume II: Frontier Extensions & Source-Code Research Handbooks",
    },
    "vol3_workbook_reference": {
        "slug": "vol3",
        "roman": "III",
        "running_code": "Vol. III",
        "badge_zh": "第三卷 · 习题与速查参考",
        "badge_en": "VOLUME III · WORKBOOK & REFERENCE",
        "kicker_zh": "全模态与语音语言模型教程 · 2.0 三卷精装版",
        "kicker_en": "OMNI & SPEECH LANGUAGE MODELS · EDITION 2.0 THREE-VOLUME SERIES",
        "accent": "#A33D22",
        "accent_soft": "#FBF1EE",
        "accent_border": "#C04A2B",
        "default_title_zh": "第三卷 · 独立习题册与按需参考附录",
        "default_title_en": "Volume III: Standalone Exercise Workbook & On-Demand Reference Appendices",
    },
    "legacy": {
        "slug": "legacy",
        "roman": "",
        "running_code": "",
        "badge_zh": "单卷全集 · 经典合订",
        "badge_en": "COMPLETE EDITION · LEGACY MONOGRAPH",
        "kicker_zh": "OMNI, SPEECH & AUDIO LANGUAGE MODELS · 开源系统教材",
        "kicker_en": "OPEN-SOURCE MONOGRAPH & ZERO-GPU LAB",
        "accent": "#1F5A92",
        "accent_soft": "#F2F5F9",
        "accent_border": "#1F5A92",
        "default_title_zh": "单卷全集 · 全部 26 篇核心章节与附录合订本",
        "default_title_en": "Complete Legacy Edition: All 26 Core Chapters & Appendices",
    },
}


_VOL_SLUG_TO_BASE_THEME: dict[str, str] = {
    "vol0": "vol0_beginner_ramp",
    "vol1": "vol1_perception_asr",
    "vol2": "vol2_thinker_brain",
    "vol3": "vol3_duplex_agent_serving",
    "vol4": "vol4_training_rl_safety",
    "vol5": "vol5_datasets_benchmarks",
    "vol6": "vol6_electives_gen_spatial",
    "vol7": "vol7_workbook_appendices",
    "vol8": "vol8_handbooks_workshops",
    "vol9": "vol9",
    "vol10": "vol10",
    "vol11": "vol11",
}
_ZH_VOL_ORDINALS = ("导引", "第一", "第二", "第三", "第四", "第五", "第六", "第七", "第八", "第九", "第十", "第十一")
_ROMAN_NUMERALS = ("0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")


def _extract_volumes_dict(container: object) -> dict[str, dict]:
    if isinstance(container, dict):
        return {str(k): v for k, v in container.items() if isinstance(v, dict)}
    if isinstance(container, list):
        out: dict[str, dict] = {}
        for idx, item in enumerate(container):
            if isinstance(item, dict):
                key = str(item.get("key") or item.get("id") or item.get("slug") or f"vol{idx}")
                out[key] = item
        return out
    return {}


def _is_v4_pdf_active(manifest: dict | None = None) -> bool:
    if not isinstance(manifest, dict):
        return False
    v4_arch = manifest.get("v4_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        return True
    keys = active_or_default_volume_keys(manifest)
    return len(keys) >= 12


def _is_multi_volume_pdf(manifest: dict | None = None) -> bool:
    if not isinstance(manifest, dict):
        return False
    return is_v3_active(manifest) or _is_v4_pdf_active(manifest) or len(active_or_default_volume_keys(manifest)) > 3


def active_or_default_volume_keys(manifest: dict | None = None) -> list[str]:
    """Return active volume keys from manifest (3 in v2, 9 in v3, 12 in v4), falling back to THREE_VOLUME_KEYS."""
    if isinstance(manifest, dict):
        v4_arch = manifest.get("v4_architecture")
        if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
            v4_vols = _extract_volumes_dict(v4_arch.get("pdf_volumes") or v4_arch.get("volumes"))
            if v4_vols:
                return list(v4_vols.keys())
        top_vols = _extract_volumes_dict(manifest.get("volumes"))
        if len(top_vols) > 3 and not is_v3_active(manifest):
            return list(top_vols.keys())
    keys = active_volume_keys(manifest)
    return keys if keys else list(THREE_VOLUME_KEYS)


def _lookup_volume_spec(manifest: dict | None, vol: str) -> dict:
    """Look up volume config across v4_architecture -> active_architecture -> v3_architecture -> v2_architecture -> top volumes."""
    if not isinstance(manifest, dict):
        return {}
    candidates = []
    v4_arch = manifest.get("v4_architecture")
    if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
        candidates.append(v4_arch.get("pdf_volumes") or v4_arch.get("volumes"))
    candidates.append(active_architecture(manifest).get("pdf_volumes"))
    if isinstance(v4_arch, dict):
        candidates.append(v4_arch.get("pdf_volumes") or v4_arch.get("volumes"))
    candidates.append(v3_architecture(manifest).get("pdf_volumes"))
    candidates.append(pdf_volumes(manifest))
    candidates.append(manifest.get("volumes"))
    for raw in candidates:
        vols = _extract_volumes_dict(raw)
        if vol in vols:
            return vols[vol]
    return {}


_THEME_COLOR_FIELDS: tuple[str, ...] = ("accent", "accent_soft", "accent_border")


def _resolve_volume_theme(vol: str, manifest: dict | None = None) -> dict[str, str]:
    """Resolve visual theme & metadata for any v2 (3-vol), v3 (9-vol), or v4 (12-vol) volume key."""
    spec = _lookup_volume_spec(manifest, vol) if isinstance(manifest, dict) else {}
    raw_slug = str(spec.get("slug") or "").strip().lower()
    if not raw_slug:
        m_slug = re.match(r"^vol0*(\d+)", str(vol).lower())
        raw_slug = f"vol{int(m_slug.group(1))}" if m_slug else str(vol).lower()
    else:
        m_slug_norm = re.match(r"^vol0*(\d+)$", raw_slug)
        if m_slug_norm:
            raw_slug = f"vol{int(m_slug_norm.group(1))}"

    if vol in VOLUME_THEME_SPECS:
        base = dict(VOLUME_THEME_SPECS[vol])
    else:
        # Never inherit v3 range_*/summary_*/title_* prose onto v4 or custom volume keys:
        # only copy the low-saturation hardcover palette fields from _VOL_SLUG_TO_BASE_THEME.
        if raw_slug in _VOL_SLUG_TO_BASE_THEME and _VOL_SLUG_TO_BASE_THEME[raw_slug] in VOLUME_THEME_SPECS:
            palette_src = VOLUME_THEME_SPECS[_VOL_SLUG_TO_BASE_THEME[raw_slug]]
        else:
            idx_m_pal = re.match(r"^vol(\d+)$", raw_slug)
            idx_val = int(idx_m_pal.group(1)) if idx_m_pal else 1
            palette_key = _VOL_SLUG_TO_BASE_THEME.get(f"vol{idx_val % 12}", "vol1_perception_asr")
            palette_src = VOLUME_THEME_SPECS[palette_key]
        base = {k: palette_src[k] for k in _THEME_COLOR_FIELDS if k in palette_src}

    vol_keys = active_or_default_volume_keys(manifest) if isinstance(manifest, dict) else []
    is_12 = len(vol_keys) >= 12 or _is_v4_pdf_active(manifest)
    idx_m = re.match(r"^vol(\d+)$", raw_slug)
    if idx_m:
        vnum = int(idx_m.group(1))
        roman = _ROMAN_NUMERALS[vnum] if vnum < len(_ROMAN_NUMERALS) else str(vnum)
        base["slug"] = f"vol{vnum}"
        base["roman"] = roman
        base["running_code"] = f"Vol. {roman}"
        if vol not in VOLUME_THEME_SPECS:
            zh_ord = _ZH_VOL_ORDINALS[vnum] if vnum < len(_ZH_VOL_ORDINALS) else f"第{vnum}"
            short_zh = str(spec.get("short_title_zh") or spec.get("title_zh") or f"Vol.{vnum}")
            short_en = str(spec.get("short_title_en") or spec.get("title_en") or f"Vol.{vnum}")
            base["badge_zh"] = str(spec.get("badge_zh") or f"{zh_ord}卷 Vol.{vnum}")
            base["badge_en"] = str(spec.get("badge_en") or f"VOL. {roman}")
            base["default_title_zh"] = short_zh
            base["default_title_en"] = short_en
    elif vol not in VOLUME_THEME_SPECS:
        base.setdefault("slug", raw_slug or str(vol))
        base.setdefault("roman", "")
        base.setdefault("running_code", str(spec.get("volume_code") or raw_slug or vol))
        base.setdefault("badge_zh", str(spec.get("badge_zh") or spec.get("volume_code") or vol))
        base.setdefault("badge_en", str(spec.get("badge_en") or spec.get("volume_code") or vol))
        base.setdefault("default_title_zh", str(spec.get("title_zh") or vol))
        base.setdefault("default_title_en", str(spec.get("title_en") or vol))

    if is_12 and vol != "legacy":
        base["kicker_zh"] = str(spec.get("kicker_zh") or "全模态与语音语言模型教程 · 4.0 十二册精装版")
        base["kicker_en"] = str(spec.get("kicker_en") or "OMNI & SPEECH LANGUAGE MODELS · EDITION 4.0 TWELVE-VOLUME SERIES")
    elif vol not in VOLUME_THEME_SPECS and vol != "legacy":
        base.setdefault("kicker_zh", "全模态与语音语言模型教程 · 分卷精装版")
        base.setdefault("kicker_en", "OMNI & SPEECH LANGUAGE MODELS · HARDCOVER SERIES")
    for field in (
        "slug",
        "roman",
        "running_code",
        "badge_zh",
        "badge_en",
        "kicker_zh",
        "kicker_en",
        "accent",
        "accent_soft",
        "accent_border",
        "range_zh",
        "range_en",
        "summary_zh",
        "summary_en",
    ):
        val = spec.get(field)
        if isinstance(val, str) and val.strip():
            base[field] = val.strip()
    if isinstance(spec.get("cover_color"), str) and spec["cover_color"].strip():
        base["accent"] = spec["cover_color"].strip()
    if isinstance(spec.get("title_zh"), str) and spec["title_zh"].strip():
        base["default_title_zh"] = spec["title_zh"].strip()
    if isinstance(spec.get("title_en"), str) and spec["title_en"].strip():
        base["default_title_en"] = spec["title_en"].strip()
    if "range_zh" not in base:
        chs = spec.get("chapters") or []
        ex_rng = spec.get("exercise_book_range") or []
        hbs = spec.get("research_handbooks") or []
        if ex_rng and len(ex_rng) == 2:
            base["range_zh"] = f"{ex_rng[0]} ～ {ex_rng[1]}"
        elif hbs:
            base["range_zh"] = f"{hbs[0].upper()} ～ {hbs[-1].upper()}（{len(hbs)} 篇手册）"
        elif chs:
            base["range_zh"] = f"{len(chs)} 篇主文"
        else:
            base["range_zh"] = base["running_code"]
    if "range_en" not in base:
        chs = spec.get("chapters") or []
        ex_rng = spec.get("exercise_book_range") or []
        hbs = spec.get("research_handbooks") or []
        if ex_rng and len(ex_rng) == 2:
            base["range_en"] = f"{ex_rng[0]} – {ex_rng[1]}"
        elif hbs:
            base["range_en"] = f"{hbs[0].upper()} – {hbs[-1].upper()} ({len(hbs)} handbooks)"
        elif chs:
            base["range_en"] = f"{len(chs)} chapters"
        else:
            base["range_en"] = base["running_code"]
    if "summary_zh" not in base:
        base["summary_zh"] = base.get("default_title_zh", "")
    if "summary_en" not in base:
        base["summary_en"] = base.get("default_title_en", "")
    return base


def normalize_pdf_volume(volume: str | None, manifest: dict | None = None) -> str:
    raw = (volume or "").strip()
    if not raw:
        if manifest is not None:
            keys = active_or_default_volume_keys(manifest)
            if keys:
                return keys[0]
        return DEFAULT_PDF_VOLUME
    if raw in ("all", "legacy"):
        return raw
    if isinstance(manifest, dict):
        active_keys = active_or_default_volume_keys(manifest)
        if raw in active_keys:
            return raw
        # Match short alias like "vol9" or "vol09" against active manifest volumes by slug or prefix
        m_short = re.fullmatch(r"vol0*(\d+)", raw.lower())
        norm_short = f"vol{int(m_short.group(1))}" if m_short else raw.lower()
        pad_short = f"vol{int(m_short.group(1)):02d}" if m_short else raw.lower()
        for k in active_keys:
            spec = _lookup_volume_spec(manifest, k)
            slug = str(spec.get("slug") or "").strip().lower()
            if slug and slug in (raw.lower(), norm_short):
                return k
            kl = k.lower()
            if kl in (raw.lower(), norm_short, pad_short) or kl.startswith(f"{norm_short}_") or kl.startswith(f"{pad_short}_"):
                return k
        # Also allow looking up any volume present across v4/v3/v2 architectures
        if _lookup_volume_spec(manifest, raw):
            return raw
    if raw in VOLUME_SHORT_ALIASES:
        if manifest is not None and not _is_multi_volume_pdf(manifest) and raw in V2_SHORT_ALIASES:
            return V2_SHORT_ALIASES[raw]
        return VOLUME_SHORT_ALIASES[raw]
    if raw not in VOLUME_CHOICES:
        raise ValueError(f"Unsupported PDF volume {raw!r}; expected one of {VOLUME_CHOICES}")
    return raw


def volume_pdf_filename(manifest: dict, volume: str, *, english: bool = False) -> str:
    """Return the canonical volume-specific PDF filename under dist/."""
    vol = normalize_pdf_volume(volume, manifest)
    spec = _lookup_volume_spec(manifest, vol)
    theme = _resolve_volume_theme(vol, manifest)
    slug = str(spec.get("slug") or theme["slug"])
    stem = "omni-lm-tutorial-en" if english else "omni-lm-tutorial"
    return f"{stem}-{slug}.pdf"


def volume_sync_default_filename(manifest: dict, volume: str, *, english: bool = False) -> str | None:
    """Volume I in v2 local mode also mirrors to the default dist/omni-lm-tutorial[-en].pdf link target."""
    vol = normalize_pdf_volume(volume, manifest)
    if vol == "vol1_core" and not _is_multi_volume_pdf(manifest):
        val = manifest.get("pdf_filename_en" if english else "pdf_filename_zh")
        return str(val) if val else None
    return None


def resolve_volume_documents(
    manifest: dict,
    volume: str = DEFAULT_PDF_VOLUME,
    *,
    english: bool = False,
    root: Path = ROOT,
) -> list[dict[str, Any]]:
    """Resolve ordered document entries (chapters, research handbooks, exercise books) for a PDF volume."""
    base = Path(root)
    vol = normalize_pdf_volume(volume, manifest)
    if vol == "all":
        raise ValueError("resolve_volume_documents requires a concrete volume, not 'all'")

    chapters = authored_chapters(manifest)
    ch_by_id = {str(ch["id"]): ch for ch in chapters}
    handbooks = authored_research(manifest)
    hb_by_id = {str(hb["id"]): hb for hb in handbooks}
    ex_docs = authored_exercise_docs(manifest)

    ch_dir = base / ("chapters_en" if english else "chapters")
    hb_dir = base / "codes" / "chapters" / "ch00" / ("research_en" if english else "research")
    site_prefix = "site_en" if english else "site"
    title_key = "title_en" if english else "title_zh"
    part_key = "part_en" if english else "part_zh"

    def _chapter_doc(ch: dict) -> dict[str, Any]:
        cid = str(ch["id"])
        html_name = "00_overview.html" if cid == "overview" else str(ch.get("html") or f"{Path(ch['file']).stem}.html")
        return {
            "kind": "chapter",
            "id": cid,
            "anchor": f"ch-{cid}",
            "file": str(ch["file"]),
            "path": ch_dir / ch["file"],
            "title": str(ch[title_key]),
            "part": str(ch.get(part_key) or ""),
            "site_rel": f"{site_prefix}/{html_name}",
            "meta": ch,
        }

    def _handbook_doc(hb: dict) -> dict[str, Any]:
        hid = str(hb["id"])
        return {
            "kind": "handbook",
            "id": hid,
            "anchor": f"hb-{hid}",
            "file": str(hb["file"]),
            "path": hb_dir / hb["file"],
            "title": str(hb[title_key]),
            "part": (
                "Part VII: Source-Code & GPU Reproduction Handbooks (HB-00 – HB-07)"
                if english
                else "源码与 GPU 复现实战研究手册（HB-00 ～ HB-07）"
            ),
            "site_rel": f"{site_prefix}/research/{hb['html']}",
            "meta": hb,
        }

    n_chapter_ex_books = len([e for e in ex_docs if not str(e.get("file") or "").startswith("capstones")])

    def _exercise_doc(ex: dict) -> dict[str, Any]:
        eid = str(ex["id"])
        ex_path = exercise_doc_path(ex, english=english, root=base)
        if is_v3_or_v4_active(manifest):
            ex_part = (
                f"Standalone Chapter Exercise Solutions ({n_chapter_ex_books} Workbooks)"
                if english
                else f"分章习题全解（{n_chapter_ex_books} 册独立题解）"
            )
        else:
            ex_part = (
                "Standalone Chapter Exercise Workbooks (23 Books · 332 Chapter Problems; +6 in App. C)"
                if english
                else "独立配套习题与零 GPU 分层解析（23 册 · 332 题，另 6 题见附录 C）"
            )
        return {
            "kind": "exercise",
            "id": eid,
            "anchor": f"ex-{eid}",
            "file": ex_path.name,
            "path": ex_path,
            "title": str(ex[title_key]),
            "part": ex_part,
            "site_rel": f"{site_prefix}/{ex['html']}",
            "meta": ex,
        }

    def _capstone_doc(cap_path: Path) -> dict[str, Any]:
        return {
            "kind": "capstone",
            "id": "capstones",
            "anchor": "ex-capstones",
            "file": cap_path.name,
            "path": cap_path,
            "title": (
                "Vol. 7 Unified System-Design Capstones (CAP-01 – CAP-16)"
                if english
                else "Vol.7 统一系统设计大题全集（CAP-01 ～ CAP-16）"
            ),
            "part": (
                "System-Design Capstones (16 Architecture Problems)"
                if english
                else "系统设计大题全集（16 道架构级大题）"
            ),
            "site_rel": f"{site_prefix}/capstones.html",
            "meta": {"id": "capstones", "file": cap_path.name, "html": "capstones.html"},
        }

    spec = _lookup_volume_spec(manifest, vol)
    if vol == "legacy" or not spec:
        return [_chapter_doc(ch) for ch in chapters]

    docs: list[dict[str, Any]] = []
    for cid in spec.get("chapters", []):
        if cid in ch_by_id:
            docs.append(_chapter_doc(ch_by_id[cid]))
    for hid in spec.get("research_handbooks", []):
        if hid in hb_by_id:
            docs.append(_handbook_doc(hb_by_id[hid]))
    if spec.get("include_exercise_books"):
        for ex in ex_docs:
            ex_path = exercise_doc_path(ex, english=english, root=base)
            if ex_path.is_file():
                docs.append(_exercise_doc(ex))
    if spec.get("include_capstones"):
        already_has_cap = any(
            d.get("file") == "capstones.md" or d.get("id") in {"capstones", "ex_capstones"}
            for d in docs
        )
        cap_path = base / ("exercises_en" if english else "exercises") / "capstones.md"
        if not already_has_cap and cap_path.is_file():
            docs.append(_capstone_doc(cap_path))
    if not docs:
        raise ValueError(f"PDF volume {vol!r} resolved to 0 documents")
    return docs

MATHJAX_SHA256 = {
    "tex-svg.js": "d4295dc33744836935c1399feece5159577b34c5c8ffb9f1c6324cd82e03a882",
    "input/tex/extensions/boldsymbol.js": "d6771fee0772db2657796c8d0e20e1878bb3237f6d3ed1e828e1834a4ff743ca",
    "a11y/sre.js": "a41dc487037b75d6dae75677e36fe2f03d1d2684f232d96f0422a11b35051660",
    "sre/mathmaps/base.json": "83311887b069476a6a4d0c6afe7f8e55075c85b44b029588739c0d835fc912b8",
    "sre/mathmaps/en.json": "19d9b309dc0d25d2bde2d3130bd3772b6d7c3f8316ebbd85306bef55ac89b2a7",
    "SRE-LICENSE": "0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594",
    "output/chtml/fonts/woff-v2/MathJax_Math-Regular.woff": "c01d3321e89b403c4b811aa153c4e618eda3421f92d8a072a02c8d190782a191",
    "output/chtml/fonts/woff-v2/MathJax_SansSerif-Regular.woff": "b418136e3b384baaadecb70bd3c48a8da9825210130b2897db808c44efc883cb",
    "output/chtml/fonts/woff-v2/MathJax_SansSerif-Bold.woff": "32792104b5ef69eded905b6d1598ed05d8087684d38e7a94d52e3c38ba16f47e",
}

PDF_CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
@page landscape-fig { size: A4 landscape; margin: 16mm; }
figure.pdf-figure-landscape,
.pdf-figure-landscape {
  page: landscape-fig;
  break-inside: avoid;
  page-break-inside: avoid;
  max-width: 100%;
  width: 100%;
  margin: 0 auto;
  text-align: center;
}
.pdf-figure-landscape img {
  max-width: 100%;
  max-height: 146mm;
  width: auto;
  height: auto;
  margin: 0 auto 4mm;
}
.pdf-figure-landscape figcaption,
.pdf-figure-landscape .pdf-figure-caption,
.pdf-figure-landscape p {
  margin: 2mm auto 0;
  max-width: 100%;
  font-size: 0.9em;
  line-height: 1.5;
  text-align: left;
  break-inside: avoid;
  page-break-inside: avoid;
}
@font-face {
  font-family: "OMNI TeX Metrics";
  src: url("../scripts/vendor/mathjax-3.2.2/output/chtml/fonts/woff-v2/MathJax_Math-Regular.woff") format("woff");
  font-weight: normal;
  font-style: normal;
}
span[data-pdf-math-id], mjx-container[jax="SVG"] {
  font-family: "OMNI TeX Metrics"; font-weight: normal; font-style: normal; font-synthesis: none;
}
* { box-sizing: border-box; }
html { margin: 0; padding: 0; background: #fff; }
body {
  margin: 0 auto; padding: 0; max-width: 174mm; background: #fff; color: #1C1E21;
  font-family: "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-variant-ligatures: none; font-size: 16px; line-height: 1.72;
}
.cover {
  page-break-after: always;
  padding: 0 0 8mm;
  border-top: none;
}
.cover-ribbon {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 5.5mm 7mm;
  margin: 0 0 14mm;
  background: #1B4978;
  color: #FFFFFF;
  border-radius: 3px;
}
.cover-ribbon-badge {
  font-size: 10.5pt;
  font-weight: 700;
  letter-spacing: .09em;
}
.cover-ribbon-series {
  font-size: 8.8pt;
  opacity: 0.92;
  letter-spacing: .04em;
}
.cover--vol0 .cover-ribbon,
.cover--vol0_beginner_ramp .cover-ribbon,
.cover--vol00_beginner_ramp .cover-ribbon { background: #2E5A6B; }
.cover--vol0 .cover-vol-title,
.cover--vol0_beginner_ramp .cover-vol-title,
.cover--vol00_beginner_ramp .cover-vol-title { color: #2E5A6B; border-left-color: #3F7488; background: #EEF5F7; }
.cover--vol1 .cover-ribbon,
.cover--vol1_perception_asr .cover-ribbon,
.cover--vol01_acoustics_codec_ssl .cover-ribbon,
.cover--vol1_core .cover-ribbon { background: #1B4978; }
.cover--vol1 .cover-vol-title,
.cover--vol1_perception_asr .cover-vol-title,
.cover--vol01_acoustics_codec_ssl .cover-vol-title,
.cover--vol1_core .cover-vol-title { color: #1B4978; border-left-color: #2B6CB0; background: #EEF4FA; }
.cover--vol2 .cover-ribbon,
.cover--vol2_thinker_brain .cover-ribbon,
.cover--vol02_perception_asr_speaker .cover-ribbon { background: #2D4A7C; }
.cover--vol2 .cover-vol-title,
.cover--vol2_thinker_brain .cover-vol-title,
.cover--vol02_perception_asr_speaker .cover-vol-title { color: #2D4A7C; border-left-color: #4064A0; background: #EFF2FA; }
.cover--vol3 .cover-ribbon,
.cover--vol3_duplex_agent_serving .cover-ribbon,
.cover--vol03_thinker_pretrain_flagships .cover-ribbon { background: #1C6356; }
.cover--vol3 .cover-vol-title,
.cover--vol3_duplex_agent_serving .cover-vol-title,
.cover--vol03_thinker_pretrain_flagships .cover-vol-title { color: #1C6356; border-left-color: #257D6D; background: #EDF6F3; }
.cover--vol4 .cover-ribbon,
.cover--vol4_training_rl_safety .cover-ribbon,
.cover--vol04_rl_interp_safety .cover-ribbon { background: #7A4624; }
.cover--vol4 .cover-vol-title,
.cover--vol4_training_rl_safety .cover-vol-title,
.cover--vol04_rl_interp_safety .cover-vol-title { color: #7A4624; border-left-color: #9A5B32; background: #FAF2EC; }
.cover--vol5 .cover-ribbon,
.cover--vol5_datasets_benchmarks .cover-ribbon,
.cover--vol05_talker_duplex_serving_agent .cover-ribbon { background: #5B437A; }
.cover--vol5 .cover-vol-title,
.cover--vol5_datasets_benchmarks .cover-vol-title,
.cover--vol05_talker_duplex_serving_agent .cover-vol-title { color: #5B437A; border-left-color: #735898; background: #F4F0FA; }
.cover--vol6 .cover-ribbon,
.cover--vol6_electives_gen_spatial .cover-ribbon,
.cover--vol06_corpora_encyclopedia .cover-ribbon { background: #3B5F47; }
.cover--vol6 .cover-vol-title,
.cover--vol6_electives_gen_spatial .cover-vol-title,
.cover--vol06_corpora_encyclopedia .cover-vol-title { color: #3B5F47; border-left-color: #4E7B5D; background: #EFF5F1; }
.cover--vol7 .cover-ribbon,
.cover--vol7_workbook_appendices .cover-ribbon,
.cover--vol07_benchmarks_eval_encyclopedia .cover-ribbon { background: #963B24; }
.cover--vol7 .cover-vol-title,
.cover--vol7_workbook_appendices .cover-vol-title,
.cover--vol07_benchmarks_eval_encyclopedia .cover-vol-title { color: #963B24; border-left-color: #B84C30; background: #FBF1EE; }
.cover--vol8 .cover-ribbon,
.cover--vol8_handbooks_workshops .cover-ribbon,
.cover--vol08_electives_gen_spatial_science .cover-ribbon { background: #34424F; }
.cover--vol8 .cover-vol-title,
.cover--vol8_handbooks_workshops .cover-vol-title,
.cover--vol08_electives_gen_spatial_science .cover-vol-title { color: #34424F; border-left-color: #4A5D6E; background: #F0F3F6; }
.cover--vol9 .cover-ribbon,
.cover--vol09_workbook_solutions_part1 .cover-ribbon { background: #2D5D5C; }
.cover--vol9 .cover-vol-title,
.cover--vol09_workbook_solutions_part1 .cover-vol-title { color: #2D5D5C; border-left-color: #3E7C7A; background: #EDF5F5; }
.cover--vol10 .cover-ribbon,
.cover--vol10_workbook_appendices .cover-ribbon { background: #49467A; }
.cover--vol10 .cover-vol-title,
.cover--vol10_workbook_appendices .cover-vol-title { color: #49467A; border-left-color: #625E9E; background: #F1F0F8; }
.cover--vol11 .cover-ribbon,
.cover--vol11_engineering_handbooks_workshops .cover-ribbon { background: #6E3F4B; }
.cover--vol11 .cover-vol-title,
.cover--vol11_engineering_handbooks_workshops .cover-vol-title { color: #6E3F4B; border-left-color: #8D5463; background: #F8EFF1; }
.cover--vol2_frontiers_handbooks .cover-ribbon { background: #1C6356; }
.cover--vol2_frontiers_handbooks .cover-vol-title { color: #1C6356; border-left-color: #237263; background: #EDF6F3; }
.cover--vol3_workbook_reference .cover-ribbon { background: #A33D22; }
.cover--vol3_workbook_reference .cover-vol-title { color: #A33D22; border-left-color: #C04A2B; background: #FBF1EE; }
.cover--legacy .cover-ribbon { background: #1F5A92; }
.cover--legacy .cover-vol-title { color: #1F5A92; border-left-color: #1F5A92; background: #F2F5F9; }
.series-map-page {
  page-break-after: always;
  break-after: page;
  break-inside: avoid;
  page-break-inside: avoid;
  max-height: 244mm;
  overflow: hidden;
  padding: 2mm 0 0;
}
.series-map-head {
  margin: 0 0 4.5mm;
  padding: 0 0 2.5mm;
  border-bottom: 1.5px solid #1B4978;
}
.series-map-kicker {
  margin: 0 0 1.2mm;
  font-size: 8.2pt;
  font-weight: 700;
  letter-spacing: .06em;
  color: #5A554D;
  text-transform: uppercase;
}
.series-map-head h2 {
  margin: 0;
  padding: 0;
  border: none;
  font-size: 13.5pt;
  line-height: 1.3;
  color: #121518;
}
.series-map-tier { margin: 0 0 3.6mm; }
.series-map-tier-label {
  margin: 0 0 1.8mm;
  font-size: 8.2pt;
  font-weight: 700;
  color: #4A4640;
  letter-spacing: .02em;
}
.series-map-grid {
  display: grid;
  gap: 2.6mm;
}
.series-map-grid--tier1 { grid-template-columns: 1fr; }
.series-map-grid--tier2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.series-map-grid--tier2-v4 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.series-map-grid--tier3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.series-map-grid--tier3-v4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.series-map-page--v4 .series-map-tier { margin: 0 0 2.4mm; }
.series-map-page--v4 .series-map-card { padding: 2.1mm 2.8mm; }
.series-map-page--v4 .series-map-title { font-size: 7.8pt; }
.series-map-page--v4 .series-map-desc { font-size: 7.0pt; line-height: 1.28; }
.series-map-card {
  position: relative;
  padding: 2.8mm 3.4mm;
  border: 0.8px solid #D8D3C8;
  border-left: 3.5px solid #8A8275;
  border-radius: 3px;
  background: #F9F8F5;
  color: #262A30;
  break-inside: avoid;
}
.series-map-card-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 4px;
  margin: 0 0 1mm;
}
.series-map-code {
  font-size: 8.6pt;
  font-weight: 700;
  color: #1B4978;
}
.series-map-range {
  font-size: 7.5pt;
  color: #5A554D;
}
.series-map-badge {
  display: inline-block;
  padding: 0.5px 5px;
  border-radius: 2px;
  background: #1B4978;
  color: #FFFFFF;
  font-size: 7pt;
  font-weight: 700;
  letter-spacing: .04em;
  white-space: nowrap;
}
.series-map-title {
  margin: 0 0 0.9mm;
  font-size: 8.4pt;
  font-weight: 700;
  line-height: 1.3;
  color: #14171A;
}
.series-map-desc {
  margin: 0;
  font-size: 7.6pt;
  line-height: 1.34;
  color: #4A4F57;
}
.series-map-card--vol0 { border-left-color: #2E5A6B; }
.series-map-card--vol1 { border-left-color: #1B4978; }
.series-map-card--vol2 { border-left-color: #2D4A7C; }
.series-map-card--vol3 { border-left-color: #1C6356; }
.series-map-card--vol4 { border-left-color: #7A4624; }
.series-map-card--vol5 { border-left-color: #5B437A; }
.series-map-card--vol6 { border-left-color: #3B5F47; }
.series-map-card--vol7 { border-left-color: #963B24; }
.series-map-card--vol8 { border-left-color: #34424F; }
.series-map-card--vol9 { border-left-color: #2D5D5C; }
.series-map-card--vol10 { border-left-color: #49467A; }
.series-map-card--vol11 { border-left-color: #6E3F4B; }
.series-map-card.is-current { border-width: 1.8px; border-left-width: 4.5px; }
.series-map-card--vol0.is-current { border-color: #2E5A6B; background: #EEF5F7; }
.series-map-card--vol0.is-current .series-map-badge { background: #2E5A6B; }
.series-map-card--vol1.is-current { border-color: #1B4978; background: #EEF4FA; }
.series-map-card--vol1.is-current .series-map-badge { background: #1B4978; }
.series-map-card--vol2.is-current { border-color: #2D4A7C; background: #EFF2FA; }
.series-map-card--vol2.is-current .series-map-badge { background: #2D4A7C; }
.series-map-card--vol3.is-current { border-color: #1C6356; background: #EDF6F3; }
.series-map-card--vol3.is-current .series-map-badge { background: #1C6356; }
.series-map-card--vol4.is-current { border-color: #7A4624; background: #FAF2EC; }
.series-map-card--vol4.is-current .series-map-badge { background: #7A4624; }
.series-map-card--vol5.is-current { border-color: #5B437A; background: #F4F0FA; }
.series-map-card--vol5.is-current .series-map-badge { background: #5B437A; }
.series-map-card--vol6.is-current { border-color: #3B5F47; background: #EFF5F1; }
.series-map-card--vol6.is-current .series-map-badge { background: #3B5F47; }
.series-map-card--vol7.is-current { border-color: #963B24; background: #FBF1EE; }
.series-map-card--vol7.is-current .series-map-badge { background: #963B24; }
.series-map-card--vol8.is-current { border-color: #34424F; background: #F0F3F6; }
.series-map-card--vol8.is-current .series-map-badge { background: #34424F; }
.series-map-card--vol9.is-current { border-color: #2D5D5C; background: #EDF5F5; }
.series-map-card--vol9.is-current .series-map-badge { background: #2D5D5C; }
.series-map-card--vol10.is-current { border-color: #49467A; background: #F1F0F8; }
.series-map-card--vol10.is-current .series-map-badge { background: #49467A; }
.series-map-card--vol11.is-current { border-color: #6E3F4B; background: #F8EFF1; }
.series-map-card--vol11.is-current .series-map-badge { background: #6E3F4B; }
.series-map-flow {
  margin: 1.4mm 0 0;
  font-size: 7.5pt;
  color: #5A554D;
}
.series-map-routes {
  margin: 3mm 0 0;
  padding: 2.8mm 3.6mm;
  background: #F4F1EA;
  border: 0.75px solid #DDD7CB;
  border-radius: 3px;
  font-size: 7.7pt;
  line-height: 1.44;
  color: #2B3038;
}
.series-map-routes p { margin: 0 0 1mm; }
.series-map-routes p:last-child { margin-bottom: 0; }
.cover-body { padding: 4mm 6mm 6mm; }
.cover-kicker { color: #7A5C43; font-weight: 700; font-size: 10pt; letter-spacing: .08em; margin: 0 0 6mm; }
.cover h1 { font-size: 24pt; line-height: 1.28; margin: 0 0 5mm; color: #121518; border: none; padding: 0; }
.cover-sub { font-size: 11.5pt; color: #5A554D; margin: 0 0 9mm; line-height: 1.5; }
.cover-vol-title {
  margin: 0 0 11mm;
  padding: 4.5mm 6mm;
  border-left: 4px solid #1B4978;
  background: #EEF4FA;
  border-radius: 0 3px 3px 0;
  font-size: 12pt;
  font-weight: 700;
  line-height: 1.45;
  color: #1B4978;
}
.cover-meta { font-size: 9.8pt; color: #3D3A35; border-top: 1px solid #DDD7CB; padding-top: 6mm; line-height: 1.78; }
.cover-meta > div { margin-bottom: 2.2mm; }
.toc-page { page-break-after: always; }
.toc-page h2 { font-size: 16pt; border-bottom: 1.5px solid #1F5A92; border-left: none; padding: 0 0 3mm; margin: 0 0 5mm; }
.toc-list { list-style: none; padding: 0; margin: 0; font-size: 9.8pt; line-height: 1.62; }
html[lang="zh-CN"] .toc-list { line-height: 1.58; }
.toc-list li { padding-right: 46pt; }
.toc-list a, .toc-list a[href^="#e"] { color: #1C1E21; text-decoration: none; white-space: normal; overflow-wrap: break-word; word-break: normal; }
.toc-part {
  margin: 9px 0 3px;
  padding: 2px 0 2px 7px;
  border-left: 3px solid #1B4978;
  font-size: 9.2pt;
  font-weight: 700;
  color: #1B4978;
  letter-spacing: .02em;
  break-after: avoid;
  page-break-after: avoid;
}
.toc-part:first-child { margin-top: 0; }
.toc-l1 { margin-top: 3px; break-after: avoid; page-break-after: avoid; }
.toc-l2 { padding-left: 14pt; color: #4A4640; font-size: 9.1pt; }
.toc-l3 { padding-left: 28pt; color: #6B655D; font-size: 8.6pt; }
.chap { page-break-before: always; }
.chap:first-of-type { page-break-before: auto; }
h1 { font-size: 23px; line-height: 1.28; margin: 0 0 12px; color: #121518; border-top: 2.5px solid #1F5A92; border-bottom: 1.5px solid #262A30; padding: 8px 0 6px; break-after: avoid; }
h2 { font-size: 19px; margin: 22px 0 10px; color: #16191D; border-left: 3.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; padding: 1px 0 5px 10px; break-after: avoid; }
h3 { font-size: 16.5px; margin: 18px 0 8px; color: #1F5A92; break-after: avoid; }
h4 { font-size: 15px; margin: 15px 0 6px; color: #2D333B; border-left: 2.5px solid #B84A2E; padding-left: 8px; break-after: avoid; }
p { margin: 0 0 0.94em; orphans: 3; widows: 3; }
ul, ol { margin: 0.45em 0 0.98em; padding-left: 1.55em; }
li { margin: 0.22em 0; }
ol.tutorial-bib-list, ul.tutorial-bib-list { font-size: 0.87em; line-height: 1.40; }
ol.tutorial-bib-list li, ul.tutorial-bib-list li { margin: 0.06em 0; orphans: 3; widows: 3; }
a { color: #1F5A92; text-decoration: none; overflow-wrap: anywhere; }
a[href^="#e"]:not([href^="#ex"]), a[href*="-eq-"], a[href^="#eq-"], a.eq-ref, a.fig-ref, .tutorial-nowrap-ref, .tutorial-nowrap-ref code, .tutorial-nowrap-ref strong, .tutorial-nowrap-ref em, .tutorial-nowrap-ref a, code.tutorial-nowrap-ref, code .tutorial-nowrap-ref, td code.tutorial-nowrap-ref, th code.tutorial-nowrap-ref, td .tutorial-nowrap-ref, th .tutorial-nowrap-ref, td .tutorial-nowrap-ref code, th .tutorial-nowrap-ref code, td .tutorial-nowrap-ref a, th .tutorial-nowrap-ref a { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
blockquote { margin: 12px 0; padding: 8px 12px; background: #F5F7F5; border-left: 3.5px solid #237263; break-inside: auto; }
section.chap > blockquote:last-child,
section.chap > blockquote:has(+ p.book-end) { break-inside: avoid; page-break-inside: avoid; }
blockquote.callout { border-radius: 0 3px 3px 0; }
blockquote.callout-boundary { background: #FDF4F2; border-left-color: #B84A2E; }
blockquote.callout-calc { background: #F2F6FA; border-left-color: #1F5A92; }
blockquote.callout-symbols { background: #F8F6F1; border-left-color: #6B7785; }
blockquote.callout-intuition { background: #F2F7F5; border-left-color: #237263; }
blockquote.callout-simulator { background: #F6F4FA; border-left-color: #5B4B9A; }
blockquote.callout-listening { background: #FBF7EE; border-left-color: #B87324; }
blockquote.callout-guide { background: #F3F6FA; border-left-color: #1B4978; }
.callout-icon, .details-icon { display: inline-block; width: 1em; height: 1em; margin-right: 0.35em; vertical-align: -0.15em; flex-shrink: 0; }
figure, .metric-box { break-inside: avoid; }
pre { background: #F4F1EA; border: 1px solid #DDD7CB; border-radius: 3px; margin: 0.65em 0; padding: 8px 11px; font-size: 12.2px; line-height: 1.46; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; break-inside: auto; }
code { font-family: Menlo, Monaco, Consolas, "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", monospace; font-variant-ligatures: none; font-size: 0.86em; background: #F4F1EA; padding: 1px 4px; border-radius: 2px; overflow-wrap: anywhere; word-break: break-word; }
code.tutorial-ex-id, .tutorial-nowrap-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
pre code { background: none; padding: 0; font-size: 1em; }
table { width: 100%; max-width: 100%; border-collapse: collapse; margin: 0.65em 0; font-size: 12.2px; border-top: 1.4px solid #262A30; border-bottom: 1.4px solid #262A30; table-layout: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { font-size: inherit; padding: 5px 6.5px; border-bottom: 0.6px solid #E2DDD2; text-align: left; vertical-align: top; word-break: normal; overflow-wrap: break-word; }
td code, th code { font-size: 0.90em; }
td code, th code, td a, th a { overflow-wrap: break-word; word-break: normal; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; word-break: keep-all; overflow-wrap: normal; }
img { max-width: 100%; max-height: 210mm; height: auto; display: block; margin: 10px auto; object-fit: contain; }
p.pdf-figure { text-align: center; margin: 10px auto 12px; break-inside: avoid; page-break-inside: avoid; }
p.pdf-figure img { margin: 0 auto; }
p.pdf-figure-svg img { width: 100%; max-width: 100%; max-height: 200mm; height: auto; display: block; margin: 0 auto; }
.pdf-compact-drawer-card {
  margin: 7px 0 10px;
  padding: 6px 10px;
  background: #F6F5F1;
  border: 0.75px solid #D8D3C8;
  border-left: 3px solid #6B7785;
  border-radius: 0 3px 3px 0;
  font-size: 9pt;
  line-height: 1.44;
  color: #2B3038;
  break-inside: avoid;
  page-break-inside: avoid;
}
.pdf-compact-drawer-head {
  margin: 0 0 2px;
  color: #1E252D;
  font-weight: 700;
}
.pdf-compact-drawer-badge {
  display: inline-block;
  margin-right: 6px;
  padding: 0.5px 5px;
  border-radius: 2px;
  background: #EAE6DC;
  border: 0.6px solid #C8C1B3;
  color: #3E4C59;
  font-size: 7.8pt;
  font-weight: 700;
  vertical-align: 0.5px;
}
.pdf-compact-drawer-note {
  margin: 0;
  color: #555A62;
  font-size: 8.5pt;
}
.pdf-compact-drawer-link {
  margin-left: 6px;
  color: #1F5A92;
  font-weight: 600;
  white-space: nowrap;
}
.pdf-sim-card {
  margin: 6px 0 9px;
  padding: 5px 10px;
  background: #FAF8F3;
  border: 0.75px solid #D8D1E6;
  border-left: 3px solid #5B4B9A;
  border-radius: 0 3px 3px 0;
  font-size: 9pt;
  line-height: 1.42;
  color: #2B3038;
  break-inside: avoid;
  page-break-inside: avoid;
}
.pdf-sim-badge {
  display: inline-block;
  margin-right: 5px;
  padding: 0.5px 5px;
  border-radius: 2px;
  background: #EFEAF7;
  border: 0.6px solid #C8BCE0;
  color: #4A3984;
  font-size: 7.8pt;
  font-weight: 700;
  vertical-align: 0.5px;
}
.pdf-sim-title { color: #16191D; font-weight: 700; }
.pdf-sim-desc { color: #4A4F57; }
.pdf-sim-link { margin-left: 6px; color: #1F5A92; font-weight: 600; white-space: nowrap; }
.pdf-audio-card {
  margin: 6px 0 9px;
  padding: 5.5px 10px;
  background: #FBF7EE;
  border: 0.75px solid #E3D3B3;
  border-left: 3px solid #B87324;
  border-radius: 0 3px 3px 0;
  font-size: 8.8pt;
  line-height: 1.4;
  color: #2B3038;
  break-inside: avoid;
  page-break-inside: avoid;
}
.pdf-audio-head { margin: 0 0 2px; color: #16191D; }
.pdf-audio-badge {
  display: inline-block;
  margin-right: 5px;
  padding: 0.5px 5px;
  border-radius: 2px;
  background: #F4E8CE;
  border: 0.6px solid #D6B980;
  color: #7A4B0C;
  font-size: 7.6pt;
  font-weight: 700;
  vertical-align: 0.5px;
}
.pdf-audio-title { color: #16191D; font-weight: 700; }
.pdf-audio-meta { margin: 0; color: #4A4F57; font-size: 8.2pt; }
.pdf-audio-link { margin-left: 5px; color: #1F5A92; font-weight: 600; white-space: nowrap; }
.pdf-audio-inline {
  display: inline-block;
  font-size: 8.2pt;
  color: #7A4B0C;
  font-weight: 600;
  white-space: nowrap;
}
.pdf-demo-card {
  margin: 6px 0 9px;
  padding: 5.5px 10px;
  background: #F2F7F5;
  border: 0.75px solid #C5DDD6;
  border-left: 3px solid #1C6356;
  border-radius: 0 3px 3px 0;
  font-size: 8.8pt;
  line-height: 1.4;
  color: #2B3038;
  break-inside: avoid;
  page-break-inside: avoid;
}
.pdf-demo-head { margin: 0 0 2px; color: #16191D; }
.pdf-demo-badge {
  display: inline-block;
  margin-right: 5px;
  padding: 0.5px 5px;
  border-radius: 2px;
  background: #DFEFEA;
  border: 0.6px solid #A8CEC3;
  color: #165247;
  font-size: 7.6pt;
  font-weight: 700;
  vertical-align: 0.5px;
}
.pdf-demo-title { color: #16191D; font-weight: 700; }
.pdf-demo-meta { margin: 0; color: #4A4F57; font-size: 8.2pt; }
.pdf-demo-link { color: #1F5A92; font-weight: 600; overflow-wrap: anywhere; }
.vol-glossary-card-page {
  page-break-before: always;
  break-before: page;
  break-inside: avoid;
  page-break-inside: avoid;
  max-height: 244mm;
  overflow: hidden;
  padding: 0;
}
.vol-glossary-head {
  margin: 0 0 3mm;
  padding: 0 0 2mm;
  border-bottom: 1.4px solid #1B4978;
}
.vol-glossary-head h2 {
  margin: 0 0 1mm;
  padding: 0;
  border: none;
  font-size: 13pt;
  line-height: 1.25;
  color: #121518;
}
.vol-glossary-sub {
  margin: 0;
  font-size: 7.8pt;
  color: #5A554D;
  line-height: 1.3;
}
.vol-glossary-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 2.3mm 3.8mm;
}
.vol-glossary-card {
  padding: 2mm 2.8mm;
  border: 0.7px solid #DDD7CB;
  border-left: 2.8px solid #1B4978;
  border-radius: 2.5px;
  background: #FAF8F4;
  max-height: 23.5mm;
  overflow: hidden;
  break-inside: avoid;
}
.vol-glossary-term {
  margin: 0 0 0.8mm;
  font-size: 8.3pt;
  font-weight: 700;
  line-height: 1.25;
  color: #14171A;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.vol-glossary-sec {
  font-weight: 600;
  color: #5A554D;
  font-size: 7.4pt;
  margin-left: 4px;
}
.vol-glossary-plain {
  margin: 0;
  font-size: 7.8pt;
  line-height: 1.3;
  color: #30353D;
}
.vol-glossary-footer {
  margin: 2.6mm 0 0;
  padding-top: 1.6mm;
  border-top: 0.75px solid #DDD7CB;
  text-align: center;
  font-size: 8pt;
  font-weight: 700;
  color: #5A554D;
}
.sim-embed-stage, .sim-activate-btn, .audio-wave-player { display: none !important; }
mjx-container { font-size: 100% !important; max-width: 100%; min-width: 0 !important; break-inside: avoid; page-break-inside: avoid; }
mjx-container[jax="SVG"][display="true"] { display: block !important; width: 100%; max-width: 100%; min-width: 0 !important; text-align: center; padding: 4px 0; box-sizing: border-box; }
mjx-container[jax="SVG"][display="true"] svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"]:not([display="true"]) { display: inline-block; max-width: 100%; min-width: 0 !important; padding-block: 1px; }
mjx-container[jax="SVG"]:not([display="true"]) svg { max-width: 100% !important; min-width: 0 !important; height: auto; }
mjx-container[jax="SVG"] svg text { font-family: "STHeiti", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important; }
body mjx-assistive-mml { width: 1px !important; max-width: 1px !important; min-width: 0 !important; height: 1px !important; overflow: hidden !important; }
td mjx-container[jax="SVG"], th mjx-container[jax="SVG"] { max-width: 100%; overflow: visible; }
td mjx-container[jax="SVG"] svg, th mjx-container[jax="SVG"] svg { max-width: 100%; height: auto; }
.pdf-table-header-math { display: inline-block; max-width: 100%; height: auto; margin: 0; padding: 0; border: 0; background: none; }
.anchor-alias { position: relative; display: inline-block; width: 0; height: 0; overflow: hidden; pointer-events: none; }
.pdf-anchor-references { position: absolute; top: -10000px; left: -10000px; font-size: 1px; line-height: 1px; color: transparent; pointer-events: none; }
.pdf-anchor-references a { color: transparent; }
.tutorial-math-tail { display: inline-block; white-space: nowrap; overflow-wrap: normal; vertical-align: baseline; overflow: visible; }
.tutorial-math-tail mjx-assistive-mml { max-width: 1px !important; min-width: 0 !important; white-space: normal; }
.tutorial-table-label { white-space: nowrap; overflow-wrap: normal; }
.tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; font-family: Menlo, Monaco, Consolas, monospace; font-size: .92em; color: #B84A2E; }
a .tutorial-exercise-id { color: inherit; }
td a .tutorial-exercise-id, th a .tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
.toc-list .tutorial-exercise-id { color: inherit; font-size: inherit; font-family: inherit; }
h3.tutorial-worked-heading { background: #FAF8F3; border-top: 1.5px solid #237263; border-bottom: 1px solid #E2DDD2; border-left: 3.5px solid #237263; color: #1A574B; padding: 5px 11px; border-radius: 2px; }
h3.tutorial-exercise-heading, h4.tutorial-exercise-heading { background: #F5F2EB; border-top: 1.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; border-left: 4px solid #1F5A92; color: #14171A; padding: 6px 12px; border-radius: 2px; }
p.tutorial-exercise-lead { background: #F5F2EB; border-top: 1.5px solid #1F5A92; border-bottom: 1px solid #DDD7CB; border-left: 4px solid #1F5A92; padding: 8px 12px; border-radius: 2px; }
.tutorial-exercise-card { background: #FAF8F3; border: 1px solid #E0DBD0; border-left: 3.5px solid #1F5A92; border-radius: 3px; padding: 9px 13px; }
.tutorial-exercise-card > :first-child { margin-top: 0; }
.tutorial-exercise-card > :last-child { margin-bottom: 0; }
.tutorial-problem-box { margin: 8px 0 10px; padding: 7px 11px; border-left: 3px solid #1F5A92; background: #F7FAFC; border-radius: 0 3px 3px 0; break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
.tutorial-problem-box > :first-child { margin-top: 0; }
.tutorial-problem-box > :last-child { margin-bottom: 0; }
.tutorial-problem-box > p.tutorial-problem-lead { border-left: none; padding-left: 0; background: none; }
.tutorial-solution-box { margin: 8px 0 14px; padding: 7px 11px; border-left: 3.5px solid #237263; background: #F3F6F4; border-radius: 0 3px 3px 0; break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
.tutorial-solution-box > :first-child { margin-top: 0; }
.tutorial-solution-box > :last-child { margin-bottom: 0; }
.tutorial-solution-box > p.tutorial-solution-lead { border-left: none; padding: 0; background: none; }
details.tutorial-disclosure,
.tutorial-hint-box {
  margin: 8px 0 12px; padding: 7px 11px;
  border: 0.75px solid #DDD7CB; border-left: 3.5px solid #1F5A92;
  background: #FAF8F3; border-radius: 0 3px 3px 0;
  break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3;
}
details.tutorial-hint,
.tutorial-hint-box {
  border-color: #E7D7B9; border-left: 3.5px solid #B87324; background: #FDF8EE;
}
details.tutorial-solution,
details.tutorial-solution-box {
  margin: 8px 0 14px; padding: 7px 11px;
  border: 0.75px solid #CFE0DA; border-left: 3.5px solid #237263;
  background: #F3F6F4; border-radius: 0 3px 3px 0;
  break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3;
}
details > summary {
  display: block; list-style: none; font-weight: 700; font-size: 0.96em; line-height: 1.45;
  margin: 0 0 6px; padding: 0 0 4px;
  border-bottom: 0.75px solid rgba(28, 30, 33, 0.10);
  color: #184775;
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
details > summary::-webkit-details-marker { display: none; }
details > summary::marker { content: ""; }
details.tutorial-hint > summary,
.tutorial-hint-box > summary { color: #7A4B0C; border-bottom-color: rgba(184, 115, 36, 0.22); }
details.tutorial-solution > summary,
details.tutorial-solution-box > summary { color: #1D5E51; border-bottom-color: rgba(35, 114, 99, 0.22); }
details > summary + * { margin-top: 0; }
details > :last-child { margin-bottom: 0; }
details.tutorial-disclosure > p.tutorial-solution-lead,
details.tutorial-disclosure > p.tutorial-problem-lead { border-left: none; padding: 0; background: none; }
.tutorial-disclosure-toolbar { display: none !important; }
details[data-pdf-mode="open-compact"] {
  font-size: 9pt; line-height: 1.42;
  margin: 6px 0 10px; padding: 6px 10px;
  border: 0.75px solid #D6D0C4; border-left: 3px solid #6B7785;
  background: #F8F7F4; border-radius: 0 3px 3px 0;
  break-inside: auto; page-break-inside: auto;
  orphans: 3; widows: 3;
}
details[data-pdf-mode="open-compact"] > summary {
  font-size: 9pt; line-height: 1.38;
  margin: 0 0 4px; padding: 0 0 3px;
  color: #3E4C59; border-bottom-color: rgba(62, 76, 89, 0.18);
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
details[data-pdf-mode="open-compact"]::details-content {
  break-inside: auto; page-break-inside: auto;
}
details[data-pdf-mode="open-compact"] p,
details[data-pdf-mode="open-compact"] li {
  font-size: 9pt; line-height: 1.42;
}
details[data-pdf-mode="open-compact"] p {
  margin: 0 0 0.52em;
}
details[data-pdf-mode="open-compact"] ul,
details[data-pdf-mode="open-compact"] ol {
  margin: 0.28em 0 0.52em;
}
details[data-pdf-mode="open-compact"] li {
  margin: 0.14em 0;
}
details[data-pdf-mode="open-compact"] h2,
details[data-pdf-mode="open-compact"] h3,
details[data-pdf-mode="open-compact"] h4 {
  font-size: 9.5pt; line-height: 1.38;
  margin: 0.65em 0 0.3em; padding: 2px 0 2px 7px;
  border-bottom: none;
  break-after: avoid; page-break-after: avoid;
}
details[data-pdf-mode="open-compact"] blockquote {
  font-size: 8.75pt; line-height: 1.38;
  margin: 0.42em 0; padding: 5px 9px;
  break-inside: auto; page-break-inside: auto;
}
details[data-pdf-mode="open-compact"] :is(.callout, .metric-box) {
  break-inside: auto; page-break-inside: auto;
}
details[data-pdf-mode="open-compact"] table {
  font-size: 8.5pt; line-height: 1.35; margin: 0.45em 0;
}
details[data-pdf-mode="open-compact"] pre {
  font-size: 8.5pt; line-height: 1.38;
}
p.tutorial-solution-lead { background: #F3F6F4; border-left: 3.5px solid #237263; padding: 6px 11px; border-radius: 0 3px 3px 0; }
p.tutorial-solution-lead > strong:first-child { color: #1D5E51; }
p.tutorial-problem-lead { border-left: 2.5px solid #1F5A92; padding-left: 10px; }
p.tutorial-problem-lead > strong:first-child { color: #1F5A92; }
p.tutorial-solution-lead,
p.tutorial-problem-lead,
p.tutorial-short-lead,
details > summary,
.tutorial-problem-box > p:first-child:not(:last-child),
.tutorial-solution-box > p:first-child:not(:last-child),
blockquote > p:first-child:not(:last-child) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
p:has(+ pre),
.tutorial-solution-box > p:has(+ table),
.tutorial-problem-box > p:has(+ table),
details > p:has(+ table),
details > p:has(+ ol),
details > p:has(+ ul),
blockquote > p:has(+ ol),
blockquote > p:has(+ ul),
blockquote > p:has(+ table) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
.tutorial-problem-box > p.tutorial-problem-lead:last-child,
.tutorial-solution-box > p.tutorial-solution-lead:last-child,
details.tutorial-disclosure > p.tutorial-solution-lead:last-child { break-after: auto; page-break-after: auto; }
details[data-pdf-mode="open-compact"] p.tutorial-compact-short-lead {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
details[data-pdf-mode="open-compact"] > p:has(+ table):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] > p:has(+ ol):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] > p:has(+ ul):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] p:has(+ pre):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] blockquote > p:first-child:not(:last-child):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] blockquote > p:has(+ table):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] blockquote > p:has(+ ol):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
details[data-pdf-mode="open-compact"] blockquote > p:has(+ ul):not(.tutorial-short-lead):not(.tutorial-compact-short-lead) {
  break-inside: auto; page-break-inside: auto;
  break-after: auto; page-break-after: auto;
}
p:has(+ details[data-pdf-mode="open-compact"]) {
  break-after: avoid; page-break-after: avoid;
}
.book-ending { break-inside: avoid; page-break-inside: avoid; }
.book-end-list { margin-top: 0; }
.book-end, .end-mark { margin-top: 16px; margin-bottom: 4px; text-align: center; font-weight: 700; color: #5A554D; border-top: 1px solid #DDD7CB; padding-top: 8px; break-before: avoid; page-break-before: avoid; }
@media print {
  body { max-width: none; margin: 0; padding: 0; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; }
  h1, h2, h3, h4 { break-after: avoid; break-inside: avoid; page-break-inside: avoid; }
  details > summary { break-after: avoid; page-break-after: avoid; break-inside: avoid; page-break-inside: avoid; }
  .chap p.tutorial-anchor-only { margin: 0; break-after: avoid; page-break-after: avoid; }
  .chap p.tutorial-short-lead, p.tutorial-exercise-lead,
  p.tutorial-solution-lead, p.tutorial-problem-lead, p.tutorial-short-lead,
  .tutorial-problem-box > p:first-child:not(:last-child),
  .tutorial-solution-box > p:first-child:not(:last-child),
  blockquote > p:first-child:not(:last-child) {
    break-inside: avoid; page-break-inside: avoid;
    break-after: avoid; page-break-after: avoid;
  }
  p:has(+ pre),
.tutorial-solution-box > p:has(+ table),
.tutorial-problem-box > p:has(+ table),
details > p:has(+ table),
details > p:has(+ ol),
details > p:has(+ ul),
blockquote > p:has(+ ol),
blockquote > p:has(+ ul),
blockquote > p:has(+ table) {
  break-inside: avoid; page-break-inside: avoid;
  break-after: avoid; page-break-after: avoid;
}
  .tutorial-problem-box > p.tutorial-problem-lead:last-child,
  .tutorial-solution-box > p.tutorial-solution-lead:last-child,
  details.tutorial-disclosure > p.tutorial-solution-lead:last-child { break-after: auto; page-break-after: auto; }
  .tutorial-problem-box, .tutorial-solution-box, .tutorial-hint-box, details { orphans: 3; widows: 3; break-inside: auto; page-break-inside: auto; }
  section.chap > blockquote:last-child,
  section.chap > blockquote:has(+ p.book-end) { break-inside: avoid; page-break-inside: avoid; }
  details[data-pdf-mode="open-compact"] {
    font-size: 9pt; line-height: 1.42;
    break-inside: auto; page-break-inside: auto;
    orphans: 3; widows: 3;
  }
  details[data-pdf-mode="open-compact"]::details-content {
    break-inside: auto; page-break-inside: auto;
  }
  details[data-pdf-mode="open-compact"] > summary {
    break-after: avoid; page-break-after: avoid;
    break-inside: avoid; page-break-inside: avoid;
  }
  details[data-pdf-mode="open-compact"] p.tutorial-compact-short-lead {
    break-inside: avoid; page-break-inside: avoid;
    break-after: avoid; page-break-after: avoid;
  }
  details[data-pdf-mode="open-compact"] > p:has(+ table):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] > p:has(+ ol):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] > p:has(+ ul):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] p:has(+ pre):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] blockquote > p:first-child:not(:last-child):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] blockquote > p:has(+ table):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] blockquote > p:has(+ ol):not(.tutorial-short-lead):not(.tutorial-compact-short-lead),
  details[data-pdf-mode="open-compact"] blockquote > p:has(+ ul):not(.tutorial-short-lead):not(.tutorial-compact-short-lead) {
    break-inside: auto; page-break-inside: auto;
    break-after: auto; page-break-after: auto;
  }
  p:has(+ details[data-pdf-mode="open-compact"]) {
    break-after: avoid; page-break-after: avoid;
  }
  .cover, .cover *, .cover--vol0, .cover--vol1, .cover--vol2, .cover--vol3,
  .cover--vol4, .cover--vol5, .cover--vol6, .cover--vol7, .cover--vol8,
  .cover--vol9, .cover--vol10, .cover--vol11,
  .cover-ribbon, .cover-vol-title, .toc-part,
  .series-map-page, .series-map-card, .series-map-card.is-current, .series-map-badge, .series-map-routes,
  .vol-glossary-card-page, .vol-glossary-card,
  h1, h2, h3, h4, th, td, code, pre, blockquote,
  .tutorial-exercise-id, .tutorial-exercise-lead, .tutorial-exercise-card,
  .tutorial-problem-box, .tutorial-solution-box, .tutorial-solution-lead,
  .tutorial-hint-box, .pdf-compact-drawer-card, .pdf-compact-drawer-badge,
  .pdf-sim-card, .pdf-sim-badge, .pdf-audio-card, .pdf-audio-badge,
  .pdf-demo-card, .pdf-demo-badge, details, details > summary {
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }
}
"""

HEADING_HTML_RE = re.compile(r"<h([1-4])(\b[^>]*)>(.*?)</h\1>", re.S)
HEADING_ANY_HTML_RE = re.compile(r"<h([1-6])(\b[^>]*)>(.*?)</h\1>", re.S | re.I)
NUM_PREFIX_RE = re.compile(r"^(\d+[a-z]?(?:\.\d+)*)\b")


def check_mathjax_assets() -> None:
    for rel, expected in MATHJAX_SHA256.items():
        path = MATHJAX_DIR / rel
        if not path.is_file():
            raise SystemExit(f"Missing local MathJax asset: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"MathJax asset SHA-256 mismatch for {rel}: {digest}")
    fonts = sorted(MATHJAX_FONT_DIR.glob("MathJax_*.woff"))
    if len(fonts) != 23 or any(p.stat().st_size == 0 for p in fonts):
        raise SystemExit(f"Incomplete local MathJax WOFF fonts: found {len(fonts)}/23")
    for toc_font in (TOC_FONT_REGULAR, TOC_FONT_BOLD):
        if not toc_font.is_file() or toc_font.stat().st_size == 0:
            raise SystemExit(f"Missing local MathJax sans-serif TOC font: {toc_font}")
    if not (MATHJAX_DIR / "LICENSE").is_file():
        raise SystemExit("Missing local MathJax LICENSE file")


def pdf_source_digest(
    manifest: dict | None = None,
    *,
    root: Path = ROOT,
    volume: str = DEFAULT_PDF_VOLUME,
    english: bool = False,
) -> str:
    base = Path(root)
    cfg = manifest if manifest is not None else load_manifest(base)
    vol = normalize_pdf_volume(volume, cfg)
    h = hashlib.sha256()
    h.update(f"volume:{vol}\0lang:{'en' if english else 'zh'}\0".encode("utf-8"))
    h.update(b"scripts/book_manifest.json\0")
    h.update(pdf_manifest_digest_bytes(cfg))
    h.update(b"\0")
    paths = [
        base / "scripts" / "build_pdf.py",
        base / "scripts" / "shared_content_render.py",
        base / "scripts" / "build_markdown_helpers.py",
        base / "scripts" / "pdf_optimize.py",
        base / "scripts" / "pdf_input_identity.py",
        base / "scripts" / "pdf_math.js",
        base / "scripts" / "inline_layout.js",
    ]
    if english:
        paths.append(base / "scripts" / "build_pdf_en.py")
    snapshot_path = base / "reports" / "snapshots" / "2026-12.json"
    if snapshot_path.is_file():
        paths.append(snapshot_path)
    en_zh_rewrite = english and workflow_stage(cfg) == "zh_rewrite"
    entries: list[tuple[Path, bool]] = [(p, False) for p in paths]
    for doc in resolve_volume_documents(cfg, vol, english=english, root=base):
        allow_en_pending = en_zh_rewrite and doc.get("kind") in {"chapter", "exercise", "capstone"}
        entries.append((doc["path"], allow_en_pending))
    entries.extend((p, False) for p in publication_assets(base, cfg, english=english))
    for p, allow_en_pending in entries:
        h.update(p.relative_to(base).as_posix().encode("utf-8"))
        h.update(b"\0")
        if allow_en_pending and not p.is_file():
            h.update(b"<zh_rewrite:en_pending>")
        else:
            h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def _strip_tags(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


def plain_text(raw_html: str) -> str:
    """Strip HTML tags and normalize whitespace while preserving HTML entities and inline TeX."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", raw_html)).strip()


def norm_text(text: str) -> str:
    """Normalize extracted PDF text for matching (NFKC + CJK radical folding + strip punctuation)."""
    s = unicodedata.normalize("NFKC", text)
    s = s.translate(str.maketrans({"⻅": "见", "⻨": "麦", "⻛": "风", "⻚": "页", "⻆": "角"}))
    s = re.sub(r"[\s·]+", "", s)
    return re.sub(r"[：:，,。；;、“”‘’「」『』（）()—–\-]", "", s)


_BOOKMARK_SUPERSCRIPT = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_BOOKMARK_SUBSCRIPT = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
_BOOKMARK_STYLE_CMDS = (
    "mathrm", "mathbf", "mathcal", "mathbb", "mathsf", "mathit", "mathtt",
    "mathfrak", "boldsymbol", "bm", "text", "textrm", "textbf", "textit",
    "operatorname*", "operatorname",
)
_BOOKMARK_OPERATORS = {
    "log", "ln", "exp", "sin", "cos", "tan", "max", "min", "arg", "det",
    "dim", "ker", "lim", "sup", "inf", "Pr", "deg", "gcd", "hom", "mod",
    "sec", "csc", "cot", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
}
_BOOKMARK_GREEK_AND_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "varpi": "π", "rho": "ρ", "varrho": "ρ",
    "sigma": "σ", "varsigma": "σ", "tau": "τ", "upsilon": "υ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "ell": "ℓ", "infty": "∞", "partial": "∂", "nabla": "∇",
    "hbar": "ℏ", "Re": "Re", "Im": "Im", "emptyset": "∅", "varnothing": "∅",
    "forall": "∀", "exists": "∃", "angle": "∠", "degree": "°",
    "sum": "∑", "prod": "∏", "int": "∫",
}
_BOOKMARK_RELATIONS = {
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷",
    "otimes": "⊗", "odot": "⊙", "oplus": "⊕",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆",
    "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩",
    "lt": "<", "gt": ">",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
    "ne": "≠", "neq": "≠", "approx": "≈", "equiv": "≡",
    "sim": "∼", "simeq": "≃", "cong": "≅", "propto": "∝",
    "perp": "⊥", "parallel": "‖", "prec": "≺", "succ": "≻",
    "preceq": "≼", "succeq": "≽",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "iff": "⇔",
    "mapsto": "↦", "dots": "…", "ldots": "…", "cdots": "⋯",
    "ast": "*", "star": "★", "dagger": "†", "circ": "∘",
}
_BOOKMARK_DELIMS = {
    "lvert": "|", "rvert": "|", "vert": "|", "mid": "|",
    "lVert": "‖", "rVert": "‖", "Vert": "‖",
    "langle": "⟨", "rangle": "⟩",
    "lceil": "⌈", "rceil": "⌉", "lfloor": "⌊", "rfloor": "⌋",
}


def _read_braced_group(text: str, pos: int):
    if pos >= len(text) or text[pos] != "{":
        return None
    depth = 0
    for idx in range(pos, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1:idx], idx + 1
    return None


def _replace_tex_command_arg(text: str, cmd: str, transform) -> str:
    token = "\\" + cmd
    out = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(token, i)
        if idx < 0:
            out.append(text[i:])
            break
        end_cmd = idx + len(token)
        if not cmd.endswith("*") and end_cmd < n and text[end_cmd].isalpha():
            out.append(text[i:end_cmd])
            i = end_cmd
            continue
        out.append(text[i:idx])
        j = end_cmd
        while j < n and text[j] == " ":
            j += 1
        braced = _read_braced_group(text, j)
        if braced is not None:
            inner, next_pos = braced
            out.append(transform(inner))
            i = next_pos
        elif j < n and (text[j].isalnum() or text[j] in "+-"):
            out.append(transform(text[j]))
            i = j + 1
        else:
            out.append(token)
            i = end_cmd
    return "".join(out)


def _replace_tex_fractions(text: str) -> str:
    for cmd in ("dfrac", "tfrac", "frac"):
        token = "\\" + cmd
        out = []
        i = 0
        n = len(text)
        while i < n:
            idx = text.find(token, i)
            if idx < 0:
                out.append(text[i:])
                break
            end_cmd = idx + len(token)
            if end_cmd < n and text[end_cmd].isalpha():
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            j = end_cmd
            while j < n and text[j] == " ":
                j += 1
            num = _read_braced_group(text, j)
            if num is None:
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            k = num[1]
            while k < n and text[k] == " ":
                k += 1
            den = _read_braced_group(text, k)
            if den is None:
                out.append(text[i:end_cmd])
                i = end_cmd
                continue
            out.append(text[i:idx])
            a, b = num[0].strip(), den[0].strip()
            a_fmt = f"({a})" if any(ch in a for ch in "+- ") else a
            b_fmt = f"({b})" if any(ch in b for ch in "+- ") else b
            out.append(f"{a_fmt}/{b_fmt}")
            i = den[1]
        text = "".join(out)
    return text


def _tex_math_to_plain(expr: str) -> str:
    s = expr.strip()
    s = re.sub(
        r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big|bigg|Bigg)(?![A-Za-z])",
        "", s,
    )
    s = re.sub(r"\\(?:quad|qquad)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\[,;: ]", " ", s)
    s = s.replace("\\!", "")
    s = s.replace("\\{", "\ue001").replace("\\}", "\ue002")
    s = re.sub(r"\\([%&#_])", r"\1", s)
    for _ in range(4):
        prev = s
        for cmd in _BOOKMARK_STYLE_CMDS:
            s = _replace_tex_command_arg(s, cmd, lambda inner: inner)
        if s == prev:
            break
    s = _replace_tex_fractions(s)
    s = _replace_tex_command_arg(
        s, "sqrt",
        lambda inner: (
            f"√{inner.strip()}"
            if re.fullmatch(r"[A-Za-z0-9]+", inner.strip())
            else f"√({inner.strip()})"
        ),
    )
    for cmd, comb in (
        ("widehat", "\u0302"), ("hat", "\u0302"),
        ("widetilde", "\u0303"), ("tilde", "\u0303"),
        ("overline", "\u0304"), ("bar", "\u0304"),
    ):
        s = _replace_tex_command_arg(
            s, cmd, lambda inner, c=comb: (inner[0] + c + inner[1:]) if inner else ""
        )
    s = _replace_tex_command_arg(s, "vec", lambda inner: inner)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ(?![A-Za-z])", "°", s)
    s = re.sub(r"\^\s*\{\s*\\top\s*\}|\^\s*\\top(?![A-Za-z])", "ᵀ", s)

    def _op_repl(match: re.Match) -> str:
        name = match.group(1)
        before = s[match.start() - 1] if match.start() > 0 else ""
        after = s[match.end()] if match.end() < len(s) else ""
        pre = " " if before and before.isalnum() else ""
        post = " " if after and after.isalnum() else ""
        return pre + name + post

    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_OPERATORS, key=len, reverse=True)) + r")(?![A-Za-z])",
        _op_repl, s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_RELATIONS, key=len, reverse=True)) + r")(?![A-Za-z])",
        lambda m: _BOOKMARK_RELATIONS[m.group(1)], s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_DELIMS, key=len, reverse=True)) + r")(?![A-Za-z])",
        lambda m: _BOOKMARK_DELIMS[m.group(1)], s,
    )
    s = re.sub(
        r"\\(" + "|".join(sorted(_BOOKMARK_GREEK_AND_SYMBOLS, key=len, reverse=True))
        + r")(?![A-Za-z])([ \t]+(?=[A-Za-z0-9(]))?",
        lambda m: _BOOKMARK_GREEK_AND_SYMBOLS[m.group(1)], s,
    )

    out = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("^", "_") and i + 1 < n:
            j = i + 1
            while j < n and s[j] == " ":
                j += 1
            braced = _read_braced_group(s, j)
            if braced is not None:
                arg, next_pos = braced
                arg = arg.strip()
            elif j < n:
                arg, next_pos = s[j], j + 1
            else:
                out.append(ch)
                i += 1
                continue
            if ch == "^":
                if arg and all(c in "0123456789+-=()ni" for c in arg):
                    out.append(arg.translate(_BOOKMARK_SUPERSCRIPT))
                else:
                    out.append("^" + arg)
            else:
                if arg and all(c in "0123456789+-" for c in arg):
                    out.append(arg.translate(_BOOKMARK_SUBSCRIPT))
                else:
                    out.append("_" + arg)
            i = next_pos
        else:
            out.append(ch)
            i += 1
    s = "".join(out)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\ue001", "{").replace("\ue002", "}")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = s.replace("\\", "")
    return re.sub(r"\s+", " ", s).strip()


def bookmark_plain_text(html_or_text: str) -> str:
    """Convert HTML/inline-LaTeX heading titles into clean Unicode for PDF /Outlines."""
    t = re.sub(r"<[^>]+>", "", html_or_text)
    t = html_lib.unescape(t)
    t = re.sub(
        r"\$\$(.+?)\$\$|\$([^$]+?)\$",
        lambda m: _tex_math_to_plain(m.group(1) if m.group(1) is not None else m.group(2)),
        t,
        flags=re.S,
    )
    if "\\" in t:
        t = _tex_math_to_plain(t)
    t = t.replace("$", "")
    return re.sub(r"\s+", " ", t).strip()


def toc_label(title: str) -> str:
    """Wrap standalone exercise IDs (E01-01) so TOC never splits them across lines."""
    def identifier_char(char: str) -> bool:
        return bool(char) and (char == "_" or unicodedata.category(char)[0] in "LNM")

    def protect(match: re.Match) -> str:
        before = title[match.start() - 1] if match.start() else ""
        after = title[match.end():match.end() + 1]
        suffix = title[match.end() + 1:match.end() + 2]
        if (
            identifier_char(before)
            or before in ("/", "\\", ".", "-")
            or identifier_char(after)
            or after in ("/", "\\", "-")
            or (after == "." and identifier_char(suffix))
        ):
            return match.group(0)
        return f'<span class="tutorial-exercise-id">{match.group(0)}</span>'

    return re.sub(r"E[0-9]{2}-[0-9]{2}", protect, title)


A_HREF_RE = re.compile(r'(<a\b[^>]*?\bhref=)(["\'])([^"\']+)\2', re.S | re.I)
PER_CHAPTER_NAV_BQ_RE = re.compile(
    r"<blockquote>\s*<p>(?:(?!</p>).)*(?:前篇：.*?(?:后篇|下一篇)：|Previous:.*?Next:).*?</p>\s*</blockquote>",
    re.S,
)
PAGE_INFO_BQ_RE = re.compile(r"<blockquote>\s*<p>📄.*?</p>\s*</blockquote>", re.S)
PAGE_INFO_P_RE = re.compile(r"<p>📄\s*(?:Page Info|Document Info|本篇信息).*?</p>", re.S)


def _html_code_and_tag_ranges(html_body: str, *, include_tags: bool = True) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges for <pre>/<code>/<script>/<style> and optionally HTML tags/comments."""
    stack: list[tuple[str, int]] = []
    ranges: list[tuple[int, int]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        raw = match.group(0)
        if raw.startswith("<!--"):
            if include_tags:
                ranges.append((match.start(), match.end()))
            continue
        tag_m = re.match(r"</?([A-Za-z][A-Za-z0-9:-]*)", raw)
        if tag_m and tag_m.group(1).lower() in {"pre", "code", "script", "style"}:
            tag = tag_m.group(1).lower()
            if raw.startswith("</"):
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0] == tag:
                        _, start = stack[idx]
                        del stack[idx:]
                        ranges.append((start, match.end()))
                        break
            elif not raw.endswith("/>"):
                stack.append((tag, match.start()))
        elif include_tags:
            ranges.append((match.start(), match.end()))
    ranges.extend((start, len(html_body)) for _, start in stack)
    return _merge_ranges(ranges)


def strip_terminal_rule(html_body: str) -> str:
    """Omit decorative chapter-end <hr> rules before forced page breaks."""
    return re.sub(r"(?:\s*<hr\s*/?>\s*)+$", "", html_body, flags=re.I)


def strip_per_chapter_chrome(html_body: str) -> str:
    """Remove per-chapter prev/next nav bars, page-info callouts, and trailing <hr> rules."""
    html_body = PER_CHAPTER_NAV_BQ_RE.sub("", html_body)
    html_body = PAGE_INFO_BQ_RE.sub("", html_body)
    html_body = PAGE_INFO_P_RE.sub("", html_body)
    return strip_terminal_rule(html_body).strip()


_DIV_TOKEN_RE = re.compile(r"</?div\b[^>]*>", re.S | re.I)
_SIM_EMBED_OPEN_RE = re.compile(r'<div\b[^>]*\bclass=(["\'])[^"\']*\bsim-embed-card\b[^"\']*\1[^>]*>', re.S | re.I)
_AUDIO_WAVE_OPEN_RE = re.compile(r'<div\b[^>]*\bclass=(["\'])[^"\']*\baudio-wave-player\b[^"\']*\1[^>]*>', re.S | re.I)
_AUDIO_TAG_BLOCK_RE = re.compile(r"<audio\b[^>]*>.*?</audio>", re.S | re.I)
_DATA_SIM_SRC_RE = re.compile(r'\bdata-sim-src=(["\'])(.*?)\1', re.S | re.I)
_DATA_SIM_TITLE_RE = re.compile(r'\bdata-sim-title=(["\'])(.*?)\1', re.S | re.I)
_SIM_SUB_RE = re.compile(
    r'<(?:span|p|div)\b[^>]*\bclass=(["\'])[^"\']*\b(?:sim-embed-sub|sim-embed-desc)\b[^"\']*\1[^>]*>(.*?)</(?:span|p|div)>',
    re.S | re.I,
)
_SIM_TITLE_FALLBACK_RE = re.compile(
    r'<(?:strong|span)\b[^>]*(?:\bclass=(["\'])[^"\']*\bsim-embed-title\b[^"\']*\1)?[^>]*>(.*?)</(?:strong|span)>',
    re.S | re.I,
)
_SIM_INFO_RE = re.compile(
    r'<div\b[^>]*\bclass=(["\'])[^"\']*\bsim-embed-info\b[^"\']*\1[^>]*>(.*?)</div>',
    re.S | re.I,
)
_FIRST_HREF_RE = re.compile(r'\bhref=(["\'])([^"\']+)\1', re.S | re.I)


def _find_balanced_div_spans(html_body: str, open_re: re.Pattern[str]) -> list[tuple[int, int]]:
    """Locate non-overlapping balanced <div>...</div> spans outside code/script/style blocks."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < len(html_body):
        m = open_re.search(html_body, pos)
        if not m:
            break
        if _inside_sorted_ranges(c_starts, c_ends, m.start()):
            pos = m.end()
            continue
        depth = 0
        end_pos = -1
        for tm in _DIV_TOKEN_RE.finditer(html_body, m.start()):
            if _inside_sorted_ranges(c_starts, c_ends, tm.start()):
                continue
            tok = tm.group(0)
            if tok.lower().startswith("</"):
                depth -= 1
                if depth == 0:
                    end_pos = tm.end()
                    break
            elif not tok.endswith("/>"):
                depth += 1
        if end_pos == -1:
            pos = m.end()
            continue
        spans.append((m.start(), end_pos))
        pos = end_pos
    return spans


def _strip_embed_query_param(raw_url: str) -> str:
    """Drop embed=1 from micro-simulator links so PDF links open the standalone full interactive page."""
    if not raw_url or "?" not in raw_url:
        return raw_url
    base, rest = raw_url.split("?", 1)
    query, frag = (rest.split("#", 1) + [""])[:2]
    kept = [
        part
        for part in query.split("&")
        if part and part.lower() not in ("embed=1", "embed=true")
    ]
    out = base + (f"?{'&'.join(kept)}" if kept else "")
    if frag:
        out += f"#{frag}"
    return out


_SIM_DESC_PREFIX_RE = re.compile(
    r"(?:公式|式|图|表|Eqs?\.?|Equations?|Figs?\.?|Figures?|Tables?)\s*$",
    re.I,
)
_SIM_DESC_ASCII_TAIL_RE = re.compile(r"[A-Za-z0-9_.\-+/%]+$")


def _truncate_sim_desc(desc: str, max_len: int, *, english: bool) -> str:
    """Truncate micro-simulator print card description on punctuation/whitespace boundaries without splitting formula numbers."""
    if len(desc) <= max_len:
        return desc
    limit = max_len - 1
    cut = desc[:limit]

    # Never leave an unclosed parenthesis/bracket/quote (e.g. '式 (14-13)' -> '式 (14-')
    bracket_pairs = (("(", ")"), ("（", "）"), ("[", "]"), ("「", "」"), ("『", "』"))
    for opener, closer in bracket_pairs:
        depth = 0
        last_open = -1
        for idx, ch in enumerate(cut):
            if ch == opener:
                if depth == 0:
                    last_open = idx
                depth += 1
            elif ch == closer and depth > 0:
                depth -= 1
        if depth > 0 and last_open > 0:
            candidate = cut[:last_open]
            candidate = _SIM_DESC_PREFIX_RE.sub("", candidate)
            if candidate.strip():
                cut = candidate

    # If the cut falls inside a contiguous ASCII/numeric/formula run, step back before that token.
    if len(cut) == limit and cut and desc[limit] not in " \t\n，。；、：,.;:)]）】」』":
        if re.match(r"[A-Za-z0-9_.\-+/%]", cut[-1]) and re.match(r"[A-Za-z0-9_.\-+/%]", desc[limit]):
            stripped_tok = _SIM_DESC_ASCII_TAIL_RE.sub("", cut)
            stripped_tok = _SIM_DESC_PREFIX_RE.sub("", stripped_tok)
            if len(stripped_tok.strip()) >= max(12, int(limit * 0.4)):
                cut = stripped_tok

    # Prefer a natural punctuation/clause boundary in the latter portion of the slice.
    min_keep = max(16, int(limit * 0.55))
    punct_chars = (". ", "; ", ", ", " — ", " - ") if english else ("。", "；", "，", "、", "：", ";", ",")
    best_punct = -1
    for p in punct_chars:
        pos = cut.rfind(p)
        if pos >= min_keep and pos > best_punct:
            best_punct = pos
    if best_punct >= min_keep:
        cut = cut[:best_punct]
    elif english and " " in cut and len(cut) == limit and not desc[limit].isspace():
        word_cut = cut.rsplit(" ", 1)[0]
        if word_cut:
            cut = word_cut

    cut = _SIM_DESC_PREFIX_RE.sub("", cut.rstrip(" ,;:-–—，；、。：（([「『"))
    return cut.rstrip(" ,;:-–—，；、。：（([「『") + "…"


def sanitize_pdf_sim_embed_cards(html_body: str, *, english: bool = False) -> str:
    """Convert interactive .sim-embed-card blocks into compact 1-line print cards without buttons/iframes."""
    if "sim-embed-card" not in html_body:
        return html_body
    spans = _find_balanced_div_spans(html_body, _SIM_EMBED_OPEN_RE)
    if not spans:
        return html_body

    badge_txt = "Interactive Lab" if english else "交互微模拟器"
    link_txt = "Open Interactive Edition ↗" if english else "在线交互版 ↗"
    sep_txt = " — " if english else "："

    out: list[str] = []
    cursor = 0
    for start, end in spans:
        block = html_body[start:end]
        open_tag_end = block.find(">") + 1
        open_tag = block[:open_tag_end]

        src_m = _DATA_SIM_SRC_RE.search(open_tag)
        href = unescape(src_m.group(2)).strip() if src_m else ""
        if not href:
            href_m = _FIRST_HREF_RE.search(block)
            href = unescape(href_m.group(2)).strip() if href_m else ""
        href = _strip_embed_query_param(href)

        title_m = _DATA_SIM_TITLE_RE.search(open_tag)
        title = re.sub(r"\s+", " ", unescape(title_m.group(2))).strip() if title_m else ""
        if not title:
            info_m = _SIM_INFO_RE.search(block)
            if info_m:
                info_clean = _SIM_SUB_RE.sub("", info_m.group(2))
                title = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", info_clean))).strip()
        if not title:
            tf_m = _SIM_TITLE_FALLBACK_RE.search(block)
            if tf_m:
                title = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", tf_m.group(2)))).strip()
        if not title:
            title = "Interactive Micro-Simulator" if english else "交互微模拟器"

        sub_m = _SIM_SUB_RE.search(block)
        desc = ""
        if sub_m:
            desc = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", sub_m.group(2)))).strip()
            desc = re.sub(
                r"^(?:(?:按需加载|Load\s+on\s+demand|On-demand)\s*[·:：]\s*"
                r"|点击展开(?:即可)?\s*"
                r"|After\s+expanding,?\s*"
                r"|展开后请切换至[^，。；]+[，。；]?\s*)+",
                "",
                desc,
                flags=re.I,
            ).strip()
            max_len = 135 if english else 78
            if len(desc) > max_len:
                desc = _truncate_sim_desc(desc, max_len, english=english)

        parts = [
            '<div class="pdf-sim-card">',
            f'<span class="pdf-sim-badge">{escape(badge_txt)}</span>',
            f'<strong class="pdf-sim-title">{escape(title)}</strong>',
        ]
        if desc:
            parts.append(f'<span class="pdf-sim-desc">{escape(sep_txt + desc)}</span>')
        if href:
            parts.append(f' <a class="pdf-sim-link" href="{escape(href, quote=True)}">{escape(link_txt)}</a>')
        parts.append("</div>")

        out.append(html_body[cursor:start])
        out.append("".join(parts))
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


_OFFICIAL_DEMO_OPEN_RE = re.compile(
    r'<div\b[^>]*\bclass=(["\'])[^"\']*\bofficial-demo-card\b[^"\']*\1[^>]*>',
    re.S | re.I,
)
_DATA_ATTR_RE_CACHE: dict[str, re.Pattern[str]] = {}
_AUDIO_SRC_ATTR_RE = re.compile(r'\bsrc=(["\'])([^"\']+)\1', re.S | re.I)
_ARIA_LABEL_ATTR_RE = re.compile(r'\baria-label=(["\'])([^"\']+)\1', re.S | re.I)
_DEMO_TITLE_EL_RE = re.compile(
    r'<(?:h[3-6]|strong|span|div|p)\b[^>]*\bclass=(["\'])[^"\']*\b(?:official-demo-title|demo-title)\b[^"\']*\1[^>]*>(.*?)</(?:h[3-6]|strong|span|div|p)>',
    re.S | re.I,
)
_DEMO_DESC_EL_RE = re.compile(
    r'<(?:p|span|div)\b[^>]*\bclass=(["\'])[^"\']*\b(?:official-demo-desc|official-demo-note|demo-desc)\b[^"\']*\1[^>]*>(.*?)</(?:p|span|div)>',
    re.S | re.I,
)
_AUDIO_TITLE_EL_RE = re.compile(
    r'<(?:strong|span|div|p)\b[^>]*\bclass=(["\'])[^"\']*\b(?:audio-wave-title|audio-title|audio-label)\b[^"\']*\1[^>]*>(.*?)</(?:strong|span|div|p)>',
    re.S | re.I,
)
_TABLE_CELL_SPAN_RE = re.compile(r"<(?:td|th)\b[^>]*>.*?</(?:td|th)>", re.S | re.I)
_LIVE_IFRAME_RE = re.compile(r"<iframe\b", re.I)
_LIVE_AUDIO_RE = re.compile(r"<audio\b", re.I)


def _extract_attr(tag_or_html: str, name: str) -> str:
    pat = _DATA_ATTR_RE_CACHE.get(name)
    if pat is None:
        pat = re.compile(rf'\b{re.escape(name)}=(["\'])(.*?)\1', re.S | re.I)
        _DATA_ATTR_RE_CACHE[name] = pat
    m = pat.search(tag_or_html)
    return unescape(m.group(2)).strip() if m else ""


def _render_pdf_audio_card_html(
    *,
    src: str,
    title: str,
    audio_id: str,
    anchor_ids: list[str],
    site_base_url: str,
    english: bool,
    inline_cell: bool = False,
) -> str:
    clean_src = src.split("?", 1)[0].split("#", 1)[0].strip()
    fname = Path(clean_src).name if clean_src else (audio_id or "audio")
    ext = Path(clean_src).suffix.lower()
    is_ogg = ext in (".ogg", ".opus")
    derived_id = audio_id or (Path(fname).stem if fname else "sample")
    alias_html = "".join(
        f'<span class="anchor-alias" id="{escape(ident, quote=True)}"></span>'
        for ident in dict.fromkeys(anchor_ids)
        if ident
    )
    if inline_cell:
        label = f"Listen Online: {fname}" if english else f"在线听诊: {fname}"
        return f'{alias_html}<span class="pdf-audio-inline">▶ [{escape(label)}]</span>'

    if is_ogg:
        badge = "Offline Listening · OGG Opus" if english else "离线听诊对照 · OGG Opus"
        fmt_note = "OGG Opus · shared export gain" if english else "OGG Opus · 同组共享增益"
    else:
        badge = "Offline Listening · WAV" if english else "离线听诊对照 · WAV"
        fmt_note = "WAV · shared export gain" if english else "WAV · 同组共享增益"
    disp_title = title or fname
    frag_id = anchor_ids[0] if anchor_ids else f"audio-{re.sub(r'[^0-9A-Za-z_-]+', '-', derived_id).strip('-')}"
    online_href = f"{site_base_url}#{frag_id}" if site_base_url else ""
    link_txt = "Interactive Listening Online ↗" if english else "在线交互听诊 ↗"
    link_html = (
        f' · <a class="pdf-audio-link" href="{escape(online_href, quote=True)}">{escape(link_txt)}</a>'
        if online_href
        else ""
    )
    if english:
        meta_html = (
            f"Track: <code>{escape(fname)}</code> ({escape(fmt_note)}) · "
            f"CLI: <code>omni_lab.py audio --id {escape(derived_id)}</code>{link_html}"
        )
    else:
        meta_html = (
            f"音轨：<code>{escape(fname)}</code>（{escape(fmt_note)}）· "
            f"终端试听：<code>omni_lab.py audio --id {escape(derived_id)}</code>{link_html}"
        )
    return (
        '<div class="pdf-audio-card">'
        f"{alias_html}"
        f'<p class="pdf-audio-head"><span class="pdf-audio-badge">{escape(badge)}</span>'
        f'<strong class="pdf-audio-title">{escape(disp_title)}</strong></p>'
        f'<p class="pdf-audio-meta">{meta_html}</p>'
        "</div>"
    )


def degrade_pdf_audio_and_demos(
    html_body: str,
    *,
    site_base_url: str = "",
    english: bool = False,
) -> str:
    """Convert .official-demo-card, .audio-wave-player, and <audio> (incl. .ogg) into compact 2-line print cards."""
    result = html_body

    # 1. Official third-party Demo cards (.official-demo-card -> .pdf-demo-card)
    if "official-demo-card" in result:
        spans = _find_balanced_div_spans(result, _OFFICIAL_DEMO_OPEN_RE)
        if spans:
            pieces: list[str] = []
            cursor = 0
            for start, end in spans:
                block = result[start:end]
                open_tag = block[: block.find(">") + 1]
                demo_id = _extract_attr(open_tag, "data-demo-id")
                title = _extract_attr(open_tag, "data-demo-title") or _extract_attr(open_tag, "data-model")
                if not title:
                    tm = _DEMO_TITLE_EL_RE.search(block) or re.search(r"<(?:h[3-6]|strong)\b[^>]*>(.*?)</(?:h[3-6]|strong)>", block, re.S | re.I)
                    if tm:
                        title = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", tm.group(tm.lastindex or 1)))).strip()
                if not title:
                    title = "Official Audio Demo" if english else "官方试听 Demo"

                desc = _extract_attr(open_tag, "data-demo-note")
                if not desc:
                    dm = _DEMO_DESC_EL_RE.search(block)
                    if dm:
                        desc = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", dm.group(2)))).strip()
                href = _extract_attr(open_tag, "data-demo-url")
                if not href:
                    hm = _FIRST_HREF_RE.search(block)
                    href = unescape(hm.group(2)).strip() if hm else ""

                lic_note = _extract_attr(open_tag, "data-license-note")
                if not lic_note:
                    lic_note = (
                        "External reference link only; audio is not redistributed in this repository."
                        if english
                        else "严禁搬运音频，仅作官方外链参考。"
                    )

                inner_ids = [m.group(2) for m in ID_ATTR_RE.finditer(block)]
                alias_html = "".join(
                    f'<span class="anchor-alias" id="{escape(ident, quote=True)}"></span>'
                    for ident in dict.fromkeys(inner_ids)
                )
                badge_prefix = "Official Demo" if english else "官方试听 Demo"
                badge = f"{badge_prefix} · {demo_id}" if demo_id else badge_prefix
                meta_parts: list[str] = []
                if desc:
                    meta_parts.append(escape(desc))
                if href:
                    meta_parts.append(
                        f'<a class="pdf-demo-link" href="{escape(href, quote=True)}">{escape(href)}</a>'
                    )
                meta_parts.append(escape(lic_note))
                sep = " · "
                card = (
                    '<div class="pdf-demo-card">'
                    f"{alias_html}"
                    f'<p class="pdf-demo-head"><span class="pdf-demo-badge">{escape(badge)}</span>'
                    f'<strong class="pdf-demo-title">{escape(title)}</strong></p>'
                    f'<p class="pdf-demo-meta">{sep.join(meta_parts)}</p>'
                    "</div>"
                )
                pieces.append(result[cursor:start])
                pieces.append(card)
                cursor = end
            pieces.append(result[cursor:])
            result = "".join(pieces)

    # 2. Waveform audio containers (.audio-wave-player -> .pdf-audio-card / .pdf-audio-inline)
    if "audio-wave-player" in result:
        spans = _find_balanced_div_spans(result, _AUDIO_WAVE_OPEN_RE)
        if spans:
            cell_ranges = [(m.start(), m.end()) for m in _TABLE_CELL_SPAN_RE.finditer(result)]
            tc_starts = [a for a, _ in cell_ranges]
            tc_ends = [b for _, b in cell_ranges]
            pieces = []
            cursor = 0
            for start, end in spans:
                block = result[start:end]
                open_tag = block[: block.find(">") + 1]
                src = _extract_attr(open_tag, "data-audio-src")
                if not src:
                    sm = _AUDIO_SRC_ATTR_RE.search(block)
                    src = unescape(sm.group(2)).strip() if sm else ""
                audio_id = _extract_attr(open_tag, "data-audio-id")
                title = (
                    _extract_attr(open_tag, "data-audio-title")
                    or _extract_attr(open_tag, "aria-label")
                )
                if not title:
                    am = _ARIA_LABEL_ATTR_RE.search(block)
                    title = unescape(am.group(2)).strip() if am else ""
                if not title:
                    tm = _AUDIO_TITLE_EL_RE.search(block)
                    if tm:
                        title = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", tm.group(2)))).strip()
                inner_ids = [m.group(2) for m in ID_ATTR_RE.finditer(block)]
                card = _render_pdf_audio_card_html(
                    src=src,
                    title=title,
                    audio_id=audio_id,
                    anchor_ids=inner_ids,
                    site_base_url=site_base_url,
                    english=english,
                    inline_cell=_inside_sorted_ranges(tc_starts, tc_ends, start),
                )
                pieces.append(result[cursor:start])
                pieces.append(card)
                cursor = end
            pieces.append(result[cursor:])
            result = "".join(pieces)

    # 3. Remaining standalone <audio>...</audio> blocks outside code/script/style
    if "<audio" in result.lower():
        code_ranges = _html_code_and_tag_ranges(result, include_tags=False)
        c_starts = [a for a, _ in code_ranges]
        c_ends = [b for _, b in code_ranges]
        cell_ranges = [(m.start(), m.end()) for m in _TABLE_CELL_SPAN_RE.finditer(result)]
        tc_starts = [a for a, _ in cell_ranges]
        tc_ends = [b for _, b in cell_ranges]

        def _repl_audio(m: re.Match) -> str:
            if _inside_sorted_ranges(c_starts, c_ends, m.start()):
                return m.group(0)
            block = m.group(0)
            open_tag = block[: block.find(">") + 1]
            src = _extract_attr(open_tag, "src")
            if not src:
                sm = _AUDIO_SRC_ATTR_RE.search(block)
                src = unescape(sm.group(2)).strip() if sm else ""
            audio_id = _extract_attr(open_tag, "data-audio-id")
            title = (
                _extract_attr(open_tag, "data-audio-title")
                or _extract_attr(open_tag, "aria-label")
                or _extract_attr(open_tag, "title")
            )
            inner_ids = [im.group(2) for im in ID_ATTR_RE.finditer(block)]
            return _render_pdf_audio_card_html(
                src=src,
                title=title,
                audio_id=audio_id,
                anchor_ids=inner_ids,
                site_base_url=site_base_url,
                english=english,
                inline_cell=_inside_sorted_ranges(tc_starts, tc_ends, m.start()),
            )

        result = _AUDIO_TAG_BLOCK_RE.sub(_repl_audio, result)

    return result


def assert_no_live_media_in_pdf_html(html_body: str) -> None:
    """Fail-closed check: compiled PDF body outside <code>/<pre>/<script>/<style> has zero <audio>/<iframe."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    for label, pattern in (("<audio", _LIVE_AUDIO_RE), ("<iframe", _LIVE_IFRAME_RE), ("audio-wave-player", _AUDIO_WAVE_OPEN_RE)):
        for m in pattern.finditer(html_body):
            if not _inside_sorted_ranges(c_starts, c_ends, m.start()):
                raise ValueError(f"Compiled PDF HTML still contains live media widget {label!r} at offset {m.start()}")


def strip_pdf_audio_placeholders(html_body: str) -> str:
    """Remove any Web-only audio waveform placeholders or <audio> widgets outside code blocks."""
    if "audio-wave-player" in html_body:
        spans = _find_balanced_div_spans(html_body, _AUDIO_WAVE_OPEN_RE)
        if spans:
            pieces: list[str] = []
            cursor = 0
            for start, end in spans:
                pieces.append(html_body[cursor:start])
                cursor = end
            pieces.append(html_body[cursor:])
            html_body = "".join(pieces)
    if "<audio" in html_body.lower():
        code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
        c_starts = [a for a, _ in code_ranges]
        c_ends = [b for _, b in code_ranges]
        html_body = _AUDIO_TAG_BLOCK_RE.sub(
            lambda m: m.group(0) if _inside_sorted_ranges(c_starts, c_ends, m.start()) else "",
            html_body,
        )
    return html_body


def monograph_end_banner(
    manifest: dict,
    *,
    english: bool = False,
    volume: str | None = None,
) -> str:
    vol = normalize_pdf_volume(volume, manifest) if volume is not None else normalize_pdf_volume(None, manifest)
    v3_banners: dict[str, tuple[str, str]] = {
        "vol0_beginner_ramp": ("—— 导引卷完 · End of Vol. 0 ——", "— End of Vol. 0 —"),
        "vol1_perception_asr": ("—— 第一卷完 · End of Vol. I ——", "— End of Vol. I —"),
        "vol2_thinker_brain": ("—— 第二卷完 · End of Vol. II ——", "— End of Vol. II —"),
        "vol3_duplex_agent_serving": ("—— 第三卷完 · End of Vol. III ——", "— End of Vol. III —"),
        "vol4_training_rl_safety": ("—— 第四卷完 · End of Vol. IV ——", "— End of Vol. IV —"),
        "vol5_datasets_benchmarks": ("—— 第五卷完 · End of Vol. V ——", "— End of Vol. V —"),
        "vol6_electives_gen_spatial": ("—— 第六卷完 · End of Vol. VI ——", "— End of Vol. VI —"),
        "vol7_workbook_appendices": ("—— 第七卷完 · End of Vol. VII ——", "— End of Vol. VII —"),
        "vol8_handbooks_workshops": ("—— 第八卷完 · End of Vol. VIII ——", "— End of Vol. VIII —"),
    }
    if vol in v3_banners:
        zh_txt, en_txt = v3_banners[vol]
        return en_txt if english else zh_txt
    if _is_multi_volume_pdf(manifest) and vol != "legacy":
        theme = _resolve_volume_theme(vol, manifest)
        roman = theme.get("roman") or ""
        slug = theme.get("slug") or ""
        m_v = re.match(r"^vol(\d+)$", slug)
        if m_v and roman:
            vnum = int(m_v.group(1))
            zh_ord = _ZH_VOL_ORDINALS[vnum] if vnum < len(_ZH_VOL_ORDINALS) else f"第{vnum}"
            return f"— End of Vol. {roman} —" if english else f"—— {zh_ord}卷完 · End of Vol. {roman} ——"
    if vol == "vol2_frontiers_handbooks":
        return "— End of Volume II —" if english else "—— 第二卷完 · End of Volume II ——"
    if vol == "vol3_workbook_reference":
        return "— End of Volume III —" if english else "—— 第三卷完 · End of Volume III ——"
    if vol == "vol1_core":
        custom_key = "monograph_end_banner_en" if english else "monograph_end_banner_zh"
        if manifest.get(custom_key):
            return str(manifest[custom_key])
        return "— End of Volume I —" if english else "—— 第一卷完 · End of Volume I ——"
    if english:
        return str(manifest.get("monograph_end_banner_en") or "— End of Monograph —")
    if manifest.get("monograph_end_banner_zh"):
        return str(manifest["monograph_end_banner_zh"])
    if manifest.get("phase") in ("chinese_complete", "bilingual_complete"):
        return "—— 全书完 · End of Monograph ——"
    return "—— 本阶段合订本完 · End of Edition ——"


def append_book_end(html_body: str, banner: str) -> str:
    """Keep the final closing block and end-of-monograph colophon on the same page."""
    stripped = strip_terminal_rule(html_body).rstrip()
    colophon = f'<p class="book-end">{escape(banner)}</p>'
    para_pattern = r"(<p\b[^>]*>(?:(?!</?p\b).)*?</p>\s*)$"
    result, count = re.subn(
        para_pattern,
        rf'<div class="book-ending">\1{colophon}</div>',
        stripped,
        flags=re.S,
    )
    if count == 1:
        return result
    # If the final chapter ends with <ol> or <ul>, keep the last list item glued to the colophon.
    list_m = re.search(r"(<(ol|ul)\b[^>]*>)((?:(?!</?\2\b).)*?)(</\2>\s*)$", stripped, flags=re.S)
    if list_m:
        tag = list_m.group(2)
        list_inner = list_m.group(3)
        li_matches = list(re.finditer(r"<li\b[^>]*>.*?</li>", list_inner, flags=re.S))
        if li_matches:
            last_li = li_matches[-1]
            before_last = list_inner[:last_li.start()].rstrip()
            tail_open = f'<{tag} start="{len(li_matches)}" class="book-end-list">' if tag == "ol" else f'<{tag} class="book-end-list">'
            prefix_list = f"{list_m.group(1)}{before_last}</{tag}>\n" if before_last.strip() else ""
            return (
                stripped[:list_m.start()]
                + prefix_list
                + f'<div class="book-ending">{tail_open}{last_li.group(0)}</{tag}>{colophon}</div>'
            )
    return f"{stripped}\n{colophon}"


_PAPER_FIG_SRC_RE = re.compile(r"(?:^|/)figures/papers/", re.I)
_PDF_IMG_WIDTH_ATTR_RE = re.compile(r'\bwidth=(["\']?)(\d+(?:\.\d+)?)\1', re.I)
_PDF_IMG_HEIGHT_ATTR_RE = re.compile(r'\bheight=(["\']?)(\d+(?:\.\d+)?)\1', re.I)
# Align with scripts/audit_paper_figures.py LAYOUT_L1_MAX_AR = 5.0:
# L0 (AR <= 2.6) standard portrait, L1 (2.6 < AR <= 5.0) portrait full-width scale,
# only L2+ (AR > 5.0) switches to a dedicated A4 landscape PDF page.
_PDF_LANDSCAPE_AR_THRESHOLD = 5.0
_ADJACENT_FIG_CAPTION_RE = re.compile(
    r"\s*(?:"
    r"<p\b[^>]*>\s*(?P<em_cap><em\b[^>]*>(?:(?!</?p\b).)*?</em>)\s*</p>"
    r"|"
    r'<p\b[^>]*\bclass=(?P<q>["\'])(?:(?!(?P=q)).)*?\bfigure-caption\b(?:(?!(?P=q)).)*?(?P=q)[^>]*>(?P<cls_cap>(?:(?!</?p\b).)*?)</p>'
    r")",
    re.S | re.I,
)


def _probe_pdf_image_size(
    src: str,
    *,
    root: Path = ROOT,
    img_tag: str = "",
) -> tuple[int, int] | None:
    """Inspect natural pixel dimensions `(width, height)` for an embedded figure image."""
    clean = str(src or "").split("?", 1)[0].split("#", 1)[0].strip().replace("\\", "/")
    candidates: list[Path] = []
    if clean and not clean.lower().startswith(("http://", "https://", "data:")):
        candidates.append((Path(root) / "dist" / clean).resolve())
        stripped = clean.lstrip("/")
        while stripped.startswith("../"):
            stripped = stripped[3:]
        while stripped.startswith("./"):
            stripped = stripped[2:]
        candidates.append((Path(root) / stripped).resolve())
        m_paper = _PAPER_FIG_SRC_RE.search(clean)
        if m_paper:
            candidates.append((Path(root) / clean[m_paper.start() :].lstrip("/")).resolve())

    img_path = next((p for p in candidates if p.is_file()), None)
    if img_path is not None:
        try:
            with img_path.open("rb") as fh:
                head = fh.read(64)
                if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                    w, h = struct.unpack(">II", head[16:24])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                if len(head) >= 30 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                    chunk = head[12:16]
                    if chunk == b"VP8X" and len(head) >= 30:
                        w = 1 + int.from_bytes(head[24:27], "little")
                        h = 1 + int.from_bytes(head[27:30], "little")
                        if w > 0 and h > 0:
                            return w, h
                    elif chunk == b"VP8 " and len(head) >= 30:
                        w = struct.unpack("<H", head[26:28])[0] & 0x3FFF
                        h = struct.unpack("<H", head[28:30])[0] & 0x3FFF
                        if w > 0 and h > 0:
                            return int(w), int(h)
                    elif chunk == b"VP8L" and len(head) >= 25:
                        bits = struct.unpack("<I", head[21:25])[0]
                        w = (bits & 0x3FFF) + 1
                        h = ((bits >> 14) & 0x3FFF) + 1
                        if w > 0 and h > 0:
                            return int(w), int(h)
                if len(head) >= 2 and head[:2] == b"\xff\xd8":
                    fh.seek(2)
                    while True:
                        byte = fh.read(1)
                        if not byte:
                            break
                        if byte != b"\xff":
                            continue
                        marker = fh.read(1)
                        while marker == b"\xff":
                            marker = fh.read(1)
                        if not marker:
                            break
                        mval = marker[0]
                        if mval in (0xD8, 0xD9) or 0xD0 <= mval <= 0xD7:
                            continue
                        seg_len_b = fh.read(2)
                        if len(seg_len_b) < 2:
                            break
                        seg_len = struct.unpack(">H", seg_len_b)[0]
                        if seg_len < 2:
                            break
                        if mval in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                            sof = fh.read(5)
                            if len(sof) == 5:
                                h, w = struct.unpack(">HH", sof[1:5])
                                if w > 0 and h > 0:
                                    return int(w), int(h)
                            break
                        fh.seek(seg_len - 2, os.SEEK_CUR)
        except OSError:
            pass
        try:
            from PIL import Image

            with Image.open(img_path) as im:
                w, h = im.size
                if w > 0 and h > 0:
                    return int(w), int(h)
        except Exception:
            pass

    if img_tag:
        wm = _PDF_IMG_WIDTH_ATTR_RE.search(img_tag)
        hm = _PDF_IMG_HEIGHT_ATTR_RE.search(img_tag)
        if wm and hm:
            try:
                w = int(float(wm.group(2)))
                h = int(float(hm.group(2)))
                if w > 0 and h > 0:
                    return w, h
            except ValueError:
                pass
    return None


def anchor_pdf_figures(
    html_body: str,
    *,
    english: bool = False,
    root: Path = ROOT,
    landscape_ar_threshold: float = _PDF_LANDSCAPE_AR_THRESHOLD,
) -> tuple[str, dict[str, str]]:
    """Anchor numbered PNG figures, vector SVGs, and primary-paper figures (with auto landscape for L2 AR > 5.0)."""
    existing_ids = {m.group(2) for m in ID_ATTR_RE.finditer(html_body)}
    fig_map: dict[str, str] = {}
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def _wrap_landscape_figure(
        id_attr: str,
        cls_parts: list[str],
        img_tag: str,
        after_pos: int,
    ) -> tuple[str, int]:
        cap_m = _ADJACENT_FIG_CAPTION_RE.match(html_body, after_pos)
        if cap_m and not _inside_sorted_ranges(c_starts, c_ends, cap_m.start()):
            cap_inner = cap_m.group("em_cap")
            if cap_inner is None:
                cap_inner = (cap_m.group("cls_cap") or "").strip()
            wrapped = (
                f'<figure{id_attr} class="{" ".join(cls_parts)}">'
                f"{img_tag}\n"
                f'<figcaption class="pdf-figure-caption">{cap_inner}</figcaption>'
                f"</figure>"
            )
            return wrapped, cap_m.end()
        return f'<figure{id_attr} class="{" ".join(cls_parts)}">{img_tag}</figure>', after_pos

    parts: list[str] = []
    cursor = 0
    for match in STANDALONE_IMG_P_RE.finditer(html_body):
        if match.start() < cursor:
            continue
        parts.append(html_body[cursor : match.start()])
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            parts.append(match.group(0))
            cursor = match.end()
            continue

        img_tag = match.group(1)
        src_m = IMG_SRC_RE.search(img_tag)
        if not src_m:
            parts.append(match.group(0))
            cursor = match.end()
            continue
        src = unescape(src_m.group(2))
        src_clean = src.split("?", 1)[0]
        is_svg = src_clean.lower().endswith(".svg")
        is_paper_fig = bool(_PAPER_FIG_SRC_RE.search(src_clean)) and not src_clean.lower().startswith(("http://", "https://"))
        is_landscape_paper = False
        if is_paper_fig:
            dims = _probe_pdf_image_size(src_clean, root=root, img_tag=img_tag)
            if dims and dims[1] > 0 and (dims[0] / dims[1]) > landscape_ar_threshold:
                is_landscape_paper = True

        num_m = FIG_NUM_IN_SRC_RE.search(src) if not is_paper_fig else None
        if not num_m:
            if is_paper_fig:
                stem = re.sub(r"[^0-9A-Za-z_-]+", "-", Path(src_clean).stem).strip("-").lower()
                fig_id = f"fig-{stem}" if stem.startswith("pf-") else f"fig-pf-{stem or 'paper'}"
                id_attr = ""
                if fig_id not in existing_ids:
                    existing_ids.add(fig_id)
                    id_attr = f' id="{fig_id}"'
                cls_parts = ["pdf-figure", "pdf-figure-paper"]
                if is_svg:
                    cls_parts.append("pdf-figure-svg")
                if is_landscape_paper:
                    cls_parts.append("pdf-figure-landscape")
                    rendered, next_cursor = _wrap_landscape_figure(id_attr, cls_parts, img_tag, match.end())
                    parts.append(rendered)
                    cursor = next_cursor
                else:
                    parts.append(f'<p{id_attr} class="{" ".join(cls_parts)}">{img_tag}</p>')
                    cursor = match.end()
                continue
            if not is_svg:
                parts.append(match.group(0))
                cursor = match.end()
                continue
            stem = re.sub(r"[^0-9A-Za-z_-]+", "-", Path(src_clean).stem).strip("-").lower()
            fig_id = f"fig-{stem}" if stem.startswith("svg") else f"fig-svg-{stem or 'diagram'}"
            id_attr = ""
            if fig_id not in existing_ids:
                existing_ids.add(fig_id)
                id_attr = f' id="{fig_id}"'
            alt_m = IMG_ALT_RE.search(img_tag)
            alt_text = unescape(alt_m.group(2)).strip() if alt_m else ""
            if id_attr and alt_text:
                for svg_key in extract_svg_figure_keys(alt_text, english=english):
                    fig_map.setdefault(svg_key, fig_id)
            parts.append(f'<p{id_attr} class="pdf-figure pdf-figure-svg">{img_tag}</p>')
            cursor = match.end()
            continue

        fig_num_key = f"{int(num_m.group(1))}{num_m.group(2)}"
        fig_id = f"fig-{fig_num_key}"
        id_attr = ""
        if fig_id not in existing_ids:
            existing_ids.add(fig_id)
            id_attr = f' id="{fig_id}"'
            fig_map[fig_num_key] = fig_id
        alt_m = IMG_ALT_RE.search(img_tag)
        alt_text = unescape(alt_m.group(2)).strip() if alt_m else ""
        if id_attr and alt_text:
            sub_m = (ALT_SUBFIG_EN_RE if english else ALT_SUBFIG_ZH_RE).match(alt_text)
            if sub_m and sub_m.group(1) not in fig_map:
                fig_map[sub_m.group(1)] = fig_id
        cls_parts = ["pdf-figure"]
        if is_svg:
            cls_parts.append("pdf-figure-svg")
        if is_landscape_paper:
            cls_parts.append("pdf-figure-landscape")
            rendered, next_cursor = _wrap_landscape_figure(id_attr, cls_parts, img_tag, match.end())
            parts.append(rendered)
            cursor = next_cursor
        else:
            parts.append(f'<p{id_attr} class="{" ".join(cls_parts)}">{img_tag}</p>')
            cursor = match.end()

    parts.append(html_body[cursor:])
    return "".join(parts), fig_map


def _prefix_explicit_ids(html_body: str, ch_anchor: str) -> str:
    """Prefix explicit HTML id attributes inside a chapter with '{ch_anchor}-' outside code blocks."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        quote_ch, raw_id = match.group(1), match.group(2)
        if raw_id.startswith(f"{ch_anchor}-") or raw_id == ch_anchor:
            return match.group(0)
        return f"id={quote_ch}{ch_anchor}-{raw_id}{quote_ch}"

    return ID_ATTR_RE.sub(repl, html_body)


_ANCHOR_NAME_ONLY_RE = re.compile(
    r'<a\b(?P<before>[^>]*?)\bname=(?P<q>["\'])(?P<val>[^"\']+)(?P=q)(?P<after>[^>]*)>',
    re.S | re.I,
)


def _promote_anchor_name_to_id(html_body: str) -> str:
    """Copy <a name='...'> to id='...' when missing so Chrome emits PDF named destinations."""
    if "name=" not in html_body.lower():
        return html_body
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    existing_ids = {
        m.group(2)
        for m in ID_ATTR_RE.finditer(html_body)
        if not _inside_sorted_ranges(c_starts, c_ends, m.start())
    }

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        full = match.group(0)
        if ID_ATTR_RE.search(full):
            return full
        name_val = match.group("val").strip()
        if not name_val or name_val in existing_ids:
            return full
        existing_ids.add(name_val)
        q = match.group("q")
        return f'<a{match.group("before")}id={q}{name_val}{q} name={q}{name_val}{q}{match.group("after")}>'

    return _ANCHOR_NAME_ONLY_RE.sub(repl, html_body)


def _normalize_pdf_media_srcs(
    html_body: str,
    *,
    source_path: Path,
    english: bool = False,
) -> str:
    """Rewrite relative <img src='...'> paths from chapter/handbook/exercise dirs to dist/-relative paths."""
    if "<img" not in html_body.lower():
        return html_body
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        raw_src = unescape(match.group(2)).strip()
        if not raw_src or raw_src.startswith(("http://", "https://", "data:", "file:")):
            return match.group(0)
        parsed = urlsplit(raw_src)
        if not parsed.path:
            return match.group(0)
        resolved = (source_path.parent / parsed.path).resolve()
        try:
            rel_from_root = resolved.relative_to(ROOT).as_posix()
        except ValueError:
            return match.group(0)
        if english and rel_from_root.startswith("figures/") and not rel_from_root.startswith("figures/papers/"):
            en_cand = ROOT / ("figures_en/" + rel_from_root[len("figures/"):])
            if en_cand.is_file():
                rel_from_root = "figures_en/" + rel_from_root[len("figures/"):]
        new_src = f"../{rel_from_root}"
        if parsed.query:
            new_src += f"?{parsed.query}"
        if parsed.fragment:
            new_src += f"#{parsed.fragment}"
        q = match.group(1)
        return f"src={q}{escape(new_src, quote=True)}{q}"

    return IMG_SRC_RE.sub(repl, html_body)


_EN_FIGURE_PATH_RE = re.compile(r"(?<!papers/)\.\./figures/(?!papers/)")
_EN_FIGURE_SRC_RE = re.compile(r'((?:src|href)=["\'])(?<!papers/)\.\./figures/(?!papers/)')


def rewrite_en_figure_srcs(html_body: str) -> str:
    """Rewrite authored ../figures/ assets to ../figures_en/ while strictly protecting shared ../figures/papers/."""
    if "../figures/" not in html_body:
        return html_body
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def _repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        return f"{match.group(1)}../figures_en/"

    return _EN_FIGURE_SRC_RE.sub(_repl, html_body)


def _build_all_doc_site_map(manifest: dict, *, english: bool = False, root: Path = ROOT) -> dict[Path, str]:
    """Map every authored chapter, research handbook, and exercise Markdown file (both langs) to its online URL."""
    base = Path(root)
    site_map: dict[Path, str] = {}
    for is_en in (False, True):
        site_dir = "site_en" if is_en else "site"
        ch_dir = base / ("chapters_en" if is_en else "chapters")
        hb_dir = base / "codes" / "chapters" / "ch00" / ("research_en" if is_en else "research")
        for ch in authored_chapters(manifest):
            cid = str(ch["id"])
            html_name = "00_overview.html" if cid == "overview" else str(ch.get("html") or f"{Path(ch['file']).stem}.html")
            site_map[(ch_dir / ch["file"]).resolve()] = f"{PUBLISHED_PAGES_BASE}{site_dir}/{html_name}"
        for hb in authored_research(manifest):
            site_map[(hb_dir / hb["file"]).resolve()] = f"{PUBLISHED_PAGES_BASE}{site_dir}/research/{hb['html']}"
        for ex in authored_exercise_docs(manifest):
            ex_path = exercise_doc_path(ex, english=is_en, root=base).resolve()
            site_map[ex_path] = f"{PUBLISHED_PAGES_BASE}{site_dir}/{ex['html']}"
        cap_path = (base / ("exercises_en" if is_en else "exercises") / "capstones.md").resolve()
        if cap_path.is_file() and cap_path not in site_map:
            site_map[cap_path] = f"{PUBLISHED_PAGES_BASE}{site_dir}/capstones.html"
    return site_map


def _rewrite_pdf_links(
    html_body: str,
    ch_id_by_file: dict[str, str],
    *,
    ch_anchor: str | None = None,
    source_path: Path | None = None,
    english: bool = False,
    in_volume_by_path: dict[Path, str] | None = None,
    all_doc_site_urls: dict[Path, str] | None = None,
) -> str:
    """Rewrite chapter-local, cross-document, cross-volume, and repository links for portable A4 PDF export."""
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def fix(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        prefix, q, raw_href = match.group(1), match.group(2), match.group(3)
        href = unescape(raw_href).strip()
        if href.startswith(("http://", "https://", "mailto:")):
            return match.group(0)
        if href.startswith("#"):
            frag = href[1:]
            if not frag:
                return match.group(0)
            if frag.startswith("course-"):
                site_dir = "site_en" if english else "site"
                url = f"{PUBLISHED_PAGES_BASE}{site_dir}/#{frag}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if (
                ch_anchor
                and not frag.startswith(f"{ch_anchor}-")
                and frag != ch_anchor
                and not frag.startswith(("ch-", "hb-", "ex-"))
            ):
                return f"{prefix}{q}#{ch_anchor}-{frag}{q}"
            return match.group(0)
        parsed = urlsplit(href)
        base = parsed.path
        frag = parsed.fragment
        frag_suffix = f"#{frag}" if frag else ""
        # 1. Resolve relative filesystem targets when source_path is known
        resolved: Path | None = None
        if source_path is not None and base:
            resolved = (source_path.parent / base).resolve()
            if in_volume_by_path and resolved in in_volume_by_path and not parsed.query:
                target_anchor = in_volume_by_path[resolved]
                target = f"#{target_anchor}-{frag}" if frag else f"#{target_anchor}"
                return f"{prefix}{q}{target}{q}"
            if all_doc_site_urls and resolved in all_doc_site_urls and not parsed.query:
                url = f"{all_doc_site_urls[resolved]}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
        # 2. Legacy filename lookup for unit tests or synthetic calls without in_volume_by_path
        cand_name = base
        if cand_name.startswith(("./", "chapters/", "chapters_en/")):
            cand_name = Path(cand_name).name
        if cand_name in ch_id_by_file and not parsed.query and in_volume_by_path is None:
            target_ch = ch_id_by_file[cand_name]
            target = f"#{target_ch}-{frag}" if frag else f"#{target_ch}"
            return f"{prefix}{q}{target}{q}"
        # 3. Published interactive labs, site pages, & repository files -> HTTPS
        if resolved is not None:
            try:
                rel_posix = resolved.relative_to(ROOT).as_posix()
            except ValueError:
                rel_posix = ""
            if rel_posix.startswith("assets/readme/lab/") and rel_posix.endswith(".html"):
                kept_params = [
                    (k, v)
                    for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if not (k.lower() == "embed" and v.lower() in ("1", "true"))
                    and not (english and k.lower() == "lang")
                ]
                if english:
                    kept_params.append(("lang", "en"))
                query = f"?{urlencode(kept_params)}" if kept_params else ""
                url = f"{PUBLISHED_PAGES_BASE}{rel_posix}{query}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if rel_posix in ("site/index.html", "site_en/index.html"):
                url = f"{PUBLISHED_PAGES_BASE}{rel_posix[:-10]}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if rel_posix.startswith(("site/", "site_en/")) and rel_posix.endswith(".html"):
                url = f"{PUBLISHED_PAGES_BASE}{rel_posix}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
            if rel_posix:
                url = f"{REPO_BLOB_BASE}{rel_posix}{frag_suffix}"
                return f"{prefix}{q}{escape(url, quote=True)}{q}"
        return match.group(0)

    return A_HREF_RE.sub(fix, html_body)


def _fallback_missing_internal_fragments(html_text: str, doc_anchors: set[str]) -> str:
    """Safely fall back unresolved cross-document/heading fragment links to their document top anchor.

    Preserves exact intra-chapter links when valid, and prevents GitHub-style slug anchors
    in handbooks/workbooks from breaking PDF compilation.
    """
    code_ranges = _html_code_and_tag_ranges(html_text, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    all_ids = {
        m.group(2)
        for m in ID_ATTR_RE.finditer(html_text)
        if not _inside_sorted_ranges(c_starts, c_ends, m.start())
    }
    ordered_anchors = sorted(doc_anchors, key=len, reverse=True)

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        prefix, q, raw_href = match.group(1), match.group(2), match.group(3)
        href = unescape(raw_href).strip()
        if not href.startswith("#") or len(href) <= 1:
            return match.group(0)
        target = href[1:]
        if target in all_ids:
            return match.group(0)
        for anchor in ordered_anchors:
            if target.startswith(f"{anchor}-"):
                return f"{prefix}{q}#{anchor}{q}"
        return match.group(0)

    return A_HREF_RE.sub(repl, html_text)


def validate_combined_html_links(html_text: str) -> None:
    """Fail fast before Chrome printing if any internal anchor is broken or any <a> uses a local path."""
    code_ranges = _html_code_and_tag_ranges(html_text, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    all_ids = {
        m.group(2)
        for m in ID_ATTR_RE.finditer(html_text)
        if not _inside_sorted_ranges(c_starts, c_ends, m.start())
    }
    broken_internal: list[str] = []
    local_hrefs: list[str] = []
    for m in A_HREF_RE.finditer(html_text):
        if _inside_sorted_ranges(c_starts, c_ends, m.start()):
            continue
        href = unescape(m.group(3)).strip()
        if href.startswith("#"):
            target = href[1:]
            if target and target not in all_ids:
                broken_internal.append(href)
        elif not href.startswith(("http://", "https://", "mailto:")):
            local_hrefs.append(href)
    if broken_internal:
        raise ValueError(
            f"Combined PDF HTML has {len(broken_internal)} broken internal link(s): {broken_internal[:10]}"
        )
    if local_hrefs:
        raise ValueError(
            f"Combined PDF HTML has {len(local_hrefs)} non-portable local link(s): {local_hrefs[:10]}"
        )


def label_pdf_math_sources(
    page: str,
    *,
    check_tex_syntax: bool = True,
    check_han_labels: bool = False,
) -> str:
    """Bind each rendered HTML math occurrence to its exact authored TeX bytes and SHA-256.

    Uses HTML tag/code boundaries (never Markdown backtick scanning on rendered HTML)
    so literal backticks inside <code> cannot swallow neighboring equations.
    """
    head, body = page.split("<body>", 1)
    protected = _html_code_and_tag_ranges(body, include_tags=True)
    pieces: list[str] = []
    cursor = 0
    for start, end in protected:
        pieces.append(body[cursor:start])
        pieces.append(re.sub(r"[^\n]", " ", body[start:end]))
        cursor = end
    pieces.append(body[cursor:])
    masked = "".join(pieces)

    math_spans = _math_ranges(masked)
    sources: list[dict[str, str]] = []
    out: list[str] = []
    cursor = 0
    for start, end in math_spans:
        raw = body[start:end]
        if HTML_TAG_RE.search(raw):
            raise ValueError(f"Matched math span unexpectedly contains HTML markup: {raw[:120]!r}")
        identity = f"{len(sources) + 1:06d}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        sources.append({"id": identity, "sha256": digest, "tex": raw})
        out.append(body[cursor:start])
        out.append(
            f'<span data-pdf-math-id="{identity}" data-pdf-math-sha="{digest}">'
            + raw.replace("<", r"\lt ")
            + "</span>"
        )
        cursor = end
    out.append(body[cursor:])
    if check_tex_syntax or check_han_labels:
        try:
            from scripts.verify_pdf_math_preflight import validate_pdf_math_sources_tex
        except ImportError:
            from verify_pdf_math_preflight import validate_pdf_math_sources_tex  # type: ignore
        validate_pdf_math_sources_tex(sources, check_han_labels=check_han_labels)
    labeled_body = "".join(out)
    data = json.dumps(sources, ensure_ascii=False).replace("<", "\\u003c")
    return (
        head
        + '<body><script type="application/json" id="pdf-math-sources">'
        + data
        + "</script>"
        + labeled_body
    )


def pdf_math_sources(html_text: str) -> list[dict[str, str]]:
    """Extract and verify the sequential math source ledger from combined HTML."""
    match = re.search(r'<script type="application/json" id="pdf-math-sources">(.*?)</script>', html_text, re.S)
    if match is None:
        raise SystemExit("Combined PDF HTML is missing #pdf-math-sources ledger")
    sources = json.loads(match.group(1))
    if (
        not isinstance(sources, list)
        or [item.get("id") for item in sources] != [f"{i + 1:06d}" for i in range(len(sources))]
    ):
        raise SystemExit("Combined PDF HTML #pdf-math-sources IDs are non-contiguous or invalid")
    for item in sources:
        if hashlib.sha256(item["tex"].encode("utf-8")).hexdigest() != item["sha256"]:
            raise SystemExit(f"Combined PDF HTML math source digest mismatch for {item.get('id')}")
    return sources


def pdf_heading_id(level: int, inner_html: str, seen: Counter, used_ids: set[str]) -> str:
    """Return a pure-ASCII deterministic heading ID for PDF named destinations (/Dests).

    Chrome percent-escapes non-ASCII IDs in PDF /Dests names; numbered sections keep
    exact ``sec-X-Y`` IDs, exercises keep ``eXX-YY``, and unnumbered headings use a
    stable ASCII SHA-1 digest ``sec-u-<10hex>`` (matching sister-repo heading_anchor).
    """
    plain = plain_text(inner_html)
    if level == 4:
        ex_m = EXERCISE_H4_RE.match(plain)
        if ex_m:
            ex_id = ex_m.group(1).lower()
            if ex_id not in used_ids:
                seen[ex_id] += 1
                used_ids.add(ex_id)
                return ex_id
            base = f"{ex_id}-heading"
            seen[base] += 1
            cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
            while cand in used_ids:
                seen[base] += 1
                cand = f"{base}-{seen[base]}"
            used_ids.add(cand)
            return cand
    m = NUM_PREFIX_RE.match(plain)
    if m:
        base = "sec-" + m.group(1).replace(".", "-")
    elif plain:
        base = "sec-u-" + hashlib.sha1(plain.encode("utf-8")).hexdigest()[:10]
    else:
        base = f"h{level}-section"
    seen[base] += 1
    cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
    while cand in used_ids:
        seen[base] += 1
        cand = f"{base}-{seen[base]}"
    used_ids.add(cand)
    return cand


def normalize_heading_hierarchy(html_body: str) -> str:
    """Eliminate heading-level skips inside a chapter body for strict PDF/UA-1 compliance.

    Keeps <h1> reserved for the chapter title and clamps skipped subheadings (plus their
    same-level siblings) so every heading satisfies `level <= prev_level + 1`, while
    preserving all `id`, `class`, and HTML attributes verbatim.
    """
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    stack: list[tuple[int, int]] = []
    h1_seen = False

    def repl(match: re.Match) -> str:
        nonlocal h1_seen
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        raw_level = int(match.group(1))
        attrs = match.group(2)
        inner = match.group(3)
        if raw_level == 1:
            if not h1_seen:
                h1_seen = True
                stack[:] = [(1, 1)]
                mapped = 1
            else:
                stack[:] = [(1, 1), (2, 2)]
                mapped = 2
        else:
            while stack and stack[-1][0] >= raw_level:
                stack.pop()
            parent_mapped = stack[-1][1] if stack else 1
            mapped = min(raw_level, parent_mapped + 1)
            stack.append((raw_level, mapped))
        return f"<h{mapped}{attrs}>{inner}</h{mapped}>"

    return HEADING_ANY_HTML_RE.sub(repl, html_body)


_DETAILS_TAG_TOKEN_RE = re.compile(r"</?details\b[^>]*>", re.S | re.I)
_COMPACT_LEAD_BEFORE_BLOCK_RE = re.compile(
    r"(<p)(\b[^>]*>)((?:(?!</?p\b).)*?)(</p>\s*)(?=<(?:table|pre|ol|ul)\b)",
    re.S | re.I,
)


def _mark_open_compact_short_leads(html_body: str) -> str:
    """Tag genuine 1-line bold/colon captions (<=90 chars) directly inside open-compact drawers."""
    if "open-compact" not in html_body:
        return html_body

    def _tag_para(pm: re.Match) -> str:
        p_open, p_attrs, p_inner, p_close = pm.group(1), pm.group(2), pm.group(3), pm.group(4)
        plain = html_lib.unescape(re.sub(r"<[^>]+>", "", p_inner)).strip()
        if not plain or len(plain) > 90 or "\n" in plain:
            return pm.group(0)
        starts_bold = bool(re.match(r"^\s*<strong\b", p_inner, flags=re.I))
        ends_colon = plain.endswith((":", "："))
        if not (starts_bold or ends_colon):
            return pm.group(0)
        if re.search(r'\bclass=(["\'])', p_attrs, flags=re.I):
            new_attrs = re.sub(
                r'(\bclass=)(["\'])([^"\']*)\2',
                lambda cm: (
                    cm.group(0)
                    if "tutorial-compact-short-lead" in cm.group(3).split()
                    else f'{cm.group(1)}{cm.group(2)}{(cm.group(3) + " tutorial-compact-short-lead").strip()}{cm.group(2)}'
                ),
                p_attrs,
                count=1,
                flags=re.I,
            )
        else:
            new_attrs = ' class="tutorial-compact-short-lead"' + p_attrs
        return f"{p_open}{new_attrs}{p_inner}{p_close}"

    # Walk balanced <details> scopes so nested non-compact <details> neither truncate nor get tagged
    stack: list[bool] = []
    out_parts: list[str] = []
    cursor = 0
    for tm in _DETAILS_TAG_TOKEN_RE.finditer(html_body):
        seg = html_body[cursor : tm.start()]
        if stack and stack[-1]:
            seg = _COMPACT_LEAD_BEFORE_BLOCK_RE.sub(_tag_para, seg)
        out_parts.append(seg)
        tok = tm.group(0)
        out_parts.append(tok)
        if tok.lower().startswith("</"):
            if stack:
                stack.pop()
        else:
            is_compact = bool(re.search(r'\bdata-pdf-mode=["\']open-compact["\']', tok, flags=re.I))
            stack.append(is_compact)
        cursor = tm.end()
    tail = html_body[cursor:]
    if stack and stack[-1]:
        tail = _COMPACT_LEAD_BEFORE_BLOCK_RE.sub(_tag_para, tail)
    out_parts.append(tail)
    return "".join(out_parts)


_SUMMARY_BLOCK_RE = re.compile(r"<summary\b[^>]*>(.*?)</summary>", re.S | re.I)
_COMPACT_PREFIX_ZH_RE = re.compile(r"^(?:进阶展开|推导证明|扩展阅读|深度展开)\s*[：:]\s*")
_COMPACT_PREFIX_EN_RE = re.compile(r"^(?:Extended\s+(?:Derivation|Reading|Notes?)|Proof|Derivation|Deep\s+Dive)\s*[:：]\s*", re.I)


_COLLAPSIBLE_T3_ATTR_RE = re.compile(
    r'\bdata-pdf-mode=["\']open-compact["\']'
    r'|\bdata-skip-tier=["\']math-skip["\']'
    r'|\bdata-tier=["\']t3["\']'
    r'|\bclass=["\'][^"\']*\b(?:t3-deep-dive|math-skip)\b[^"\']*["\']',
    re.I,
)


def collapse_open_compact_details_to_cards(
    html_body: str,
    *,
    online_url: str = "",
    english: bool = False,
) -> str:
    """Replace `open-compact` / `T3` / `data-skip-tier="math-skip"` drawers with clean 2-line citation cards."""
    if not _COLLAPSIBLE_T3_ATTR_RE.search(html_body):
        return html_body
    code_ranges = _html_code_and_tag_ranges(html_body, include_tags=False)
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    # Collect top-level balanced <details> spans marked open-compact / T3 / math-skip
    stack: list[tuple[int, int, str]] = []
    compact_spans: list[tuple[int, int]] = []
    for tm in _DETAILS_TAG_TOKEN_RE.finditer(html_body):
        if _inside_sorted_ranges(c_starts, c_ends, tm.start()):
            continue
        tok = tm.group(0)
        if tok.lower().startswith("</"):
            if stack:
                start_pos, _end_open, open_tok = stack.pop()
                if not stack and _COLLAPSIBLE_T3_ATTR_RE.search(open_tok):
                    compact_spans.append((start_pos, tm.end()))
        elif not tok.endswith("/>"):
            stack.append((tm.start(), tm.end(), tok))

    if not compact_spans:
        return html_body

    badge = "Extended Derivation" if english else "进阶展开"
    note_txt = (
        "Full derivation and extended details are kept in the interactive online edition to preserve reading flow."
        if english
        else "完整数学推导与扩展细节收归在线交互版，保持主干阅读心流连贯。"
    )
    link_txt = "Expand Online ↗" if english else "在线展开全文 ↗"
    prefix_re = _COMPACT_PREFIX_EN_RE if english else _COMPACT_PREFIX_ZH_RE

    out: list[str] = []
    cursor = 0
    for start, end in compact_spans:
        block = html_body[start:end]
        sum_m = _SUMMARY_BLOCK_RE.search(block)
        raw_summary = sum_m.group(1).strip() if sum_m else ""
        # Strip inline icon SVG if present, keep clean text + inline math/code
        clean_summary = re.sub(r"<svg\b[^>]*>.*?</svg>", "", raw_summary, flags=re.S | re.I).strip()
        clean_summary = prefix_re.sub("", clean_summary).strip()
        if not clean_summary:
            clean_summary = "Extended Derivation & Notes" if english else "进阶推导与扩展说明"
        # Preserve any explicit HTML IDs inside the drawer as hidden anchor aliases to prevent broken links
        inner_ids = [m.group(2) for m in ID_ATTR_RE.finditer(block)]
        alias_spans = "".join(f'<span class="anchor-alias" id="{escape(ident, quote=True)}"></span>' for ident in inner_ids)
        link_html = (
            f' <a class="pdf-compact-drawer-link" href="{escape(online_url, quote=True)}">{escape(link_txt)}</a>'
            if online_url
            else ""
        )
        card = (
            '<div class="pdf-compact-drawer-card">'
            f"{alias_spans}"
            f'<p class="pdf-compact-drawer-head"><span class="pdf-compact-drawer-badge">{escape(badge)}</span>'
            f'<span class="pdf-compact-drawer-title">{clean_summary}</span></p>'
            f'<p class="pdf-compact-drawer-note">{escape(note_txt)}{link_html}</p>'
            "</div>"
        )
        out.append(html_body[cursor:start])
        out.append(card)
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


def force_open_pdf_details(html_body: str) -> str:
    """Force every content <details> open in PDF print HTML and attach hint/solution box classes."""
    opened = enhance_details(html_body, force_open=True, pdf_box_classes=True)
    return _mark_open_compact_short_leads(opened)


def transform_pdf_details_for_volume(
    html_body: str,
    *,
    volume: str = DEFAULT_PDF_VOLUME,
    online_url: str = "",
    english: bool = False,
    manifest: dict | None = None,
) -> str:
    """Handle `<details>` per volume policy: core main volumes collapse T3/open-compact to 2-line cards; Vol.0/workbook/handbook volumes expand all."""
    vol = normalize_pdf_volume(volume, manifest)
    processed = html_body
    should_collapse = vol == "vol1_core" or vol in V3_COLLAPSE_T3_VOLUMES
    if not should_collapse and manifest is not None and vol not in V3_FULL_EXPAND_VOLUMES and vol not in THREE_VOLUME_KEYS and vol != "legacy":
        spec = _lookup_volume_spec(manifest, vol)
        slug = str(spec.get("slug") or _resolve_volume_theme(vol, manifest).get("slug") or "").lower()
        if (
            slug != "vol0"
            and not spec.get("include_exercise_books")
            and not spec.get("research_handbooks")
            and not spec.get("full_expand_details")
        ):
            should_collapse = True
    if should_collapse:
        processed = collapse_open_compact_details_to_cards(
            processed, online_url=online_url, english=english
        )
    return force_open_pdf_details(processed)


MAX_NOWRAP_VISIBLE_CHARS = 24
_NOWRAP_PROTECTED_TAGS = frozenset({"pre", "code", "script", "style"})
_NOWRAP_PROTECTED_CLASSES = frozenset(
    {
        "tutorial-nowrap-ref",
        "tutorial-nowrap-id",
        "tutorial-exercise-id",
        "tutorial-ex-id",
    }
)
_NOWRAP_PROTECTED_ANCHOR_CLASSES = frozenset({"eq-ref", "fig-ref"})
_HS = r"[ \t\u00a0]"

# Lexical compound stems ending in '表' or '图' where the trailing character is a bound noun
# morpheme (e.g. '检索表', '总表', '词表', '代表', '上表', '全景图', '蓝图', '地图', '配图'), NOT a
# standalone cross-reference prefix ('表 3-2', '图 136'). Note: '子表'/'附表' and '联动'+'图'/
# '下方'+'图' are intentionally excluded so '子表 1', '联动图 126', and '下方图 0' remain active.
_ZH_COMPOUND_BIAO_PREFIX_RE = re.compile(
    r"(?:词|字|码|列|总|图|报|仪|秒|电|水|链|页|段|样|代|发|外|上|下|前|本|该|此|查"
    r"|检索|对照|演进|消歧|速查|参数|配置|路由|哈希|散列|查找|映射|跳转"
    r"|符号|术语|时间|日程|进度|价格|计费|评估|检查|核对|统计|汇总|摘要"
    r"|一览|明细|属性|特征|状态|转移|真值|字母|音标|词汇|数据|工作|顺序"
    r"|线性|邻接|分区|注册|样式)$"
)
_ZH_COMPOUND_TU_PREFIX_RE = re.compile(
    r"(?:配|蓝|地|插|截|草|上|下|本|该|此"
    r"|全景|示意|架构|路线|热力|直方|散点|饼状|柱状|折线|流程|时序|拓扑"
    r"|缩略|脑电|心电|语谱|频谱|声谱|星云|动态|静态|原理)$"
)

_ZH_SHORT_REF_RE = re.compile(
    r"(?:"
    r"第" + _HS + r"*\d+(?:" + _HS + r"*[–—\-~～、/]" + _HS + r"*\d+){0,2}" + _HS + r"*(?:章|节|层|阶段|篇|条|步|讲|课|卷|部分|轮|帧)"
    r"|阶段" + _HS + r"*\d+[A-Za-z]?(?:" + _HS + r"*[–—\-~～]" + _HS + r"*\d+[A-Za-z]?)?(?![A-Za-z0-9_])"
    r"|附录" + _HS + r"*[A-C]\d*(?:" + _HS + r"*[–—\-~～]" + _HS + r"*[A-C]\d*)?(?![A-Za-z0-9_])"
    r"|关卡" + _HS + r"*[1-5][A-Za-z]?(?:" + _HS + r"*[+–—\-~～]" + _HS + r"*[1-5][A-Za-z]?)*(?![A-Za-z0-9_])"
    r"|实验室" + _HS + r"*[1-6](?:" + _HS + r"*[–—\-~～]" + _HS + r"*[1-6])?(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_\-])E\d{2}[a-z]?-\d{2}\.\.\d{2}(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_\-])Sim[\-–— \t\u00a0]?(?:0[1-9]|1[0-9])(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_\-])SIM[\-–—][A-Za-z](?![A-Za-z0-9_\-])"
    r"|图" + _HS + r"*\d+(?:-[Ss][Vv][Gg](?:-\d+|\d+)?|-[Aa][Rr][Cc][Hh](?:-\d+)?|-[A-Z](?![A-Za-z]))(?![A-Za-z0-9_.])"
    r"|(?:图|表)" + _HS + r"*(?!(?:19|20)\d{2}\s*[年～~–—\-])\d+(?!-[Ss][Vv][Gg])(?!-[Aa][Rr][Cc][Hh])(?!-[A-Z](?![A-Za-z]))(?:\([a-z0-9]{1,3}\)|[A-Za-z])?(?:[\-–—~～]\d+(?:\([a-z0-9]{1,3}\)|[A-Za-z])?)?(?![A-Za-z0-9_.])(?!" + _HS + r"*(?:张|幅|份|套|分钟|小时))"
    r"|(?:公式|(?<!公)式)" + _HS + r"*(?:\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)(?:" + _HS + r"*[–—\-~～]" + _HS + r"*\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\))?|\d+[a-z]?[-–—]\d+[a-z]?(?:" + _HS + r"*[–—\-~～]" + _HS + r"*\d+[a-z]?[-–—]\d+[a-z]?)?)(?![A-Za-z0-9_.])"
    r"|\(\d+[a-z]?[-–—]\d+[a-z]?\)" + _HS + r"*[–—\-~～]" + _HS + r"*\(\d+[a-z]?[-–—]\d+[a-z]?\)"
    r"|(?<![A-Za-z0-9_\u4e00-\u9fff])[cC][hH]\d{1,2}" + _HS + r"*清单"
    r")"
)

_EN_SHORT_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])(?:"
    r"(?:Chs?\.?|Chapters?)" + _HS + r"+\d+(?:[\-–—~～]\d+)?(?!\.\d)"
    r"|(?:Secs?\.?|Sections?)" + _HS + r"+\d+(?:\.\d+)*(?:[\-–—~～]\d+(?:\.\d+)*)?"
    r"|(?:Figs?\.?|Figures?)" + _HS + r"+\d+(?:-[Ss][Vv][Gg](?:-\d+|\d+)?|-[Aa][Rr][Cc][Hh](?:-\d+)?|-[A-Z](?![A-Za-z]))"
    r"|(?:Figs?\.?|Figures?|Tables?)" + _HS + r"+\d+(?!-[Ss][Vv][Gg])(?!-[Aa][Rr][Cc][Hh])(?!-[A-Z](?![A-Za-z]))(?:\([a-z0-9]{1,3}\)|[A-Za-z])?(?:[\-–—~～]\d+(?:\([a-z0-9]{1,3}\)|[A-Za-z])?)?(?!\.\d)"
    r"|(?:Eqs?\.?|Equations?)" + _HS + r"+(?:\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)(?:" + _HS + r"*[\-–—~～]" + _HS + r"*\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\))?|\d+(?:[\-–—~～]\d+)*[a-z]?)(?!\.\d)"
    r"|\(\d+[a-z]?[-–—]\d+[a-z]?\)" + _HS + r"*[\-–—~～]" + _HS + r"*\(\d+[a-z]?[-–—]\d+[a-z]?\)"
    r"|(?:Apps?\.?|Appendi(?:x|ces))" + _HS + r"+[A-C](?:[\-–—~～][A-C])?"
    r"|Tracks?" + _HS + r"+[A-D](?:[\-–—~～][A-D])?"
    r"|Stages?" + _HS + r"+[0-9][A-Za-z]?(?:[\-–—~～→][0-9][A-Za-z]?)?"
    r"|Parts?" + _HS + r"+(?:[IVX]{1,4}|[1-5])(?:[\-–—~～](?:[IVX]{1,4}|[1-5]))?"
    r"|Gates?" + _HS + r"+[1-5][A-Za-z]?(?:" + _HS + r"*[+–—\-~～]" + _HS + r"*[1-5][A-Za-z]?)*"
    r"|Labs?" + _HS + r"+[1-6](?:[\-–—~～][1-6])?(?!" + _HS + r"*\." + _HS + r"+[A-Z0-9])"
    r"|E\d{2}[a-z]?-\d{2}\.\.\d{2}"
    r"|Sim[\-–— \t\u00a0]?(?:0[1-9]|1[0-9])"
    r"|SIM[\-–—][A-Za-z](?!\-)"
    r"|[cC][hH]\d{1,2}" + _HS + r"+Manifest"
    r")(?![A-Za-z0-9_])"
)


def _line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    pos = 0
    while True:
        idx = text.find("\n", pos)
        if idx == -1:
            break
        offsets.append(idx + 1)
        pos = idx + 1
    return offsets


class _NowrapProtectedRangeParser(HTMLParser):
    """Locate protected HTML subtrees and raw tag/comment byte spans for safe text wrapping."""

    def __init__(
        self,
        html_text: str,
        *,
        protect_anchors: bool = True,
        protect_inline_code: bool = True,
        protect_nowrap_spans: bool = True,
    ) -> None:
        super().__init__(convert_charrefs=False)
        self._html = html_text
        self._offsets = _line_start_offsets(html_text)
        self._protect_anchors = protect_anchors
        self._protect_inline_code = protect_inline_code
        self._protect_nowrap_spans = protect_nowrap_spans
        self._stack: list[tuple[str, int]] = []
        self.protected_ranges: list[tuple[int, int]] = []
        self.tag_ranges: list[tuple[int, int]] = []
        self.comment_ranges: list[tuple[int, int]] = []

    def _to_index(self, lineno: int, col: int) -> int:
        return self._offsets[lineno - 1] + col

    def _is_protected(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in _NOWRAP_PROTECTED_TAGS:
            if tag == "code" and not self._protect_inline_code:
                pass
            else:
                return True
        class_val = ""
        for k, v in attrs:
            if k == "class" and v:
                class_val = v
                break
        if not class_val:
            return False
        classes = set(class_val.split())
        if classes & _NOWRAP_PROTECTED_CLASSES:
            if (
                not self._protect_nowrap_spans
                and tag == "span"
                and classes == {"tutorial-nowrap-ref"}
            ):
                pass
            else:
                return True
        if self._protect_anchors and tag == "a" and (classes & _NOWRAP_PROTECTED_ANCHOR_CLASSES):
            return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raw = self.get_starttag_text() or ""
        start = self._to_index(*self.getpos())
        self.tag_ranges.append((start, start + len(raw)))
        if self._is_protected(tag.lower(), attrs):
            self._stack.append((tag.lower(), start))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raw = self.get_starttag_text() or ""
        start = self._to_index(*self.getpos())
        self.tag_ranges.append((start, start + len(raw)))

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        start = self._to_index(*self.getpos())
        close_idx = self._html.find(">", start)
        end = close_idx + 1 if close_idx != -1 else len(self._html)
        self.tag_ranges.append((start, end))
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag_l:
                _, open_start = self._stack.pop(i)
                if not self._stack:
                    self.protected_ranges.append((open_start, end))
                break

    def handle_comment(self, data: str) -> None:
        start = self._to_index(*self.getpos())
        end_idx = self._html.find("-->", start + 4)
        end = end_idx + 3 if end_idx != -1 else len(self._html)
        self.tag_ranges.append((start, end))
        self.comment_ranges.append((start, end))

    def handle_decl(self, decl: str) -> None:
        start = self._to_index(*self.getpos())
        end_idx = self._html.find(">", start + 2)
        end = end_idx + 1 if end_idx != -1 else len(self._html)
        self.tag_ranges.append((start, end))
        self.comment_ranges.append((start, end))

    def finalize(self) -> None:
        if self._stack:
            self.protected_ranges.append((self._stack[0][1], len(self._html)))


def _mask_char_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return text
    chars = list(text)
    n = len(chars)
    for start, end in ranges:
        s = max(0, start)
        e = min(n, end)
        if s < e:
            chars[s:e] = ["\x00"] * (e - s)
    return "".join(chars)


def _masked_math_ranges(masked_html: str) -> list[tuple[int, int]]:
    """Identify $...$ and $$...$$ math spans without crossing NUL-masked HTML boundaries."""
    ranges: list[tuple[int, int]] = []
    n = len(masked_html)
    i = 0

    def is_escaped(idx: int) -> bool:
        bs = 0
        j = idx - 1
        while j >= 0 and masked_html[j] == "\\":
            bs += 1
            j -= 1
        return (bs % 2) == 1

    while i < n:
        if masked_html[i] != "$" or is_escaped(i):
            i += 1
            continue
        if i + 1 < n and masked_html[i + 1] == "$":
            end = masked_html.find("$$", i + 2)
            while end != -1 and is_escaped(end):
                end = masked_html.find("$$", end + 2)
            if end != -1 and "\x00" not in masked_html[i + 2 : end]:
                ranges.append((i, end + 2))
                i = end + 2
                continue
            i += 2
            continue
        if i + 1 < n and masked_html[i + 1] not in (" ", "\t", "\n", "\r", "\x00"):
            j = i + 1
            found = -1
            while j < n:
                if masked_html[j] == "\x00":
                    break
                if (
                    masked_html[j] == "$"
                    and not is_escaped(j)
                    and masked_html[j - 1] not in (" ", "\t", "\n", "\r")
                ):
                    if j + 1 < n and masked_html[j + 1].isdigit():
                        j += 1
                        continue
                    found = j
                    break
                j += 1
            if found != -1:
                ranges.append((i, found + 1))
                i = found + 1
                continue
        i += 1
    return ranges


_ANCHOR_TAG_PAT = r'<a\b[^>]*\bclass="[^"]*\b(?:eq-ref|fig-ref)\b[^"]*"[^>]*>[^<]{1,22}</a>'
_SUBFIG_SUFFIX_PAT = r'(?:\([a-zA-Z0-9]{1,3}\))?'
_EN_PREFIXED_ANCHOR_REF_RE = re.compile(
    r'(?<![A-Za-z0-9_\-])(?:Eqs?\.?|Equations?|Figs?\.?|Figures?)[ \t\u00a0]*'
    + _ANCHOR_TAG_PAT
    + _SUBFIG_SUFFIX_PAT
    + r'(?:[ \t\u00a0]*[–—\-~～][ \t\u00a0]*' + _ANCHOR_TAG_PAT + _SUBFIG_SUFFIX_PAT + r')?'
)
_ZH_PREFIXED_ANCHOR_REF_RE = re.compile(
    r'(?:公式|(?<!公)式|图)[ \t\u00a0]*'
    + _ANCHOR_TAG_PAT
    + _SUBFIG_SUFFIX_PAT
    + r'(?:[ \t\u00a0]*[–—\-~～][ \t\u00a0]*' + _ANCHOR_TAG_PAT + _SUBFIG_SUFFIX_PAT + r')?'
)
_BARE_ANCHOR_RANGE_REF_RE = re.compile(
    _ANCHOR_TAG_PAT
    + _SUBFIG_SUFFIX_PAT
    + r'[ \t\u00a0]*[–—\-~～][ \t\u00a0]*'
    + _ANCHOR_TAG_PAT
    + _SUBFIG_SUFFIX_PAT
)
_ANCHOR_SUBFIG_SUFFIX_REF_RE = re.compile(_ANCHOR_TAG_PAT + r'\([a-zA-Z0-9]{1,3}\)')

_ALLOWED_CROSS_INLINE_TAGS = frozenset({"code", "strong", "b", "em", "i"})
_INLINE_TAG_TOKEN_RE = re.compile(r"<(/?)([A-Za-z0-9]+)(?:\s[^>]*)?>")
_INLINE_CODE_ELEM_RE = re.compile(r"<code(?P<attrs>\b[^>]*)>(?P<body>[^<>]{1,160})</code>", re.S | re.I)
_INLINE_CODE_DISQUALIFY_RE = re.compile(
    r"[$\\]|--[A-Za-z0-9]|[_]|\.(?:py|json|ya?ml|sh|md|txt|csv|png|svg|pdf|wav|html|m?js)\b",
    re.I,
)
_INLINE_CODE_ATOM_PAT = r"<code\b[^>]*>[^<>]{1,24}</code>"
_INLINE_WRAPPED_CODE_ATOM_PAT = (
    r"(?:<(?:strong|b|em|i)\b[^>]*>" + _HS + r"*" + _INLINE_CODE_ATOM_PAT + _HS + r"*</(?:strong|b|em|i)>|"
    + _INLINE_CODE_ATOM_PAT
    + r")"
)
_CROSS_TAG_RANGE_SEP_PAT = r"[ \t\u00a0]*(?:[–—\-~～]|&ndash;|&mdash;)[ \t\u00a0]*"
_ZH_CROSS_TAG_REF_RES = (
    re.compile(
        r"(?:公式|(?<!公)式)[ \t\u00a0]*"
        + _INLINE_WRAPPED_CODE_ATOM_PAT
        + r"(?:" + _CROSS_TAG_RANGE_SEP_PAT + _INLINE_WRAPPED_CODE_ATOM_PAT + r")?"
    ),
    re.compile(
        r"第[ \t\u00a0]*" + _INLINE_WRAPPED_CODE_ATOM_PAT + r"[ \t\u00a0]*(?:章|节|层|阶段|篇|条|步|讲|课|卷|部分|轮|帧)"
    ),
    re.compile(_INLINE_CODE_ATOM_PAT + _CROSS_TAG_RANGE_SEP_PAT + _INLINE_CODE_ATOM_PAT),
)
_EN_CROSS_TAG_REF_RES = (
    re.compile(
        r"(?<![A-Za-z0-9_\-])(?:Equations?|Eqs?\.?|Figs?\.?|Figures?|Tables?|Chs?\.?|Chapters?|Secs?\.?|Sections?)[ \t\u00a0]*"
        + _INLINE_WRAPPED_CODE_ATOM_PAT
        + r"(?:" + _CROSS_TAG_RANGE_SEP_PAT + _INLINE_WRAPPED_CODE_ATOM_PAT + r")?"
    ),
    re.compile(_INLINE_CODE_ATOM_PAT + _CROSS_TAG_RANGE_SEP_PAT + _INLINE_CODE_ATOM_PAT),
)


def _is_balanced_inline_html(fragment: str) -> bool:
    stack: list[str] = []
    for m in _INLINE_TAG_TOKEN_RE.finditer(fragment):
        is_close, tag = bool(m.group(1)), m.group(2).lower()
        if tag not in _ALLOWED_CROSS_INLINE_TAGS:
            return False
        if not is_close:
            stack.append(tag)
        else:
            if not stack or stack.pop() != tag:
                return False
    return not stack


def _add_nowrap_class_to_attrs(attrs: str) -> str:
    if re.search(r'\bclass\s*=\s*["\'][^"\']*\btutorial-nowrap-ref\b', attrs, re.I):
        return attrs
    m = re.search(r'\bclass\s*=\s*(?P<q>["\'])(?P<val>.*?)(?P=q)', attrs, re.I)
    if m:
        merged = (m.group("val").strip() + " tutorial-nowrap-ref").strip()
        return attrs[: m.start("val")] + merged + attrs[m.end("val") :]
    return f'{attrs} class="tutorial-nowrap-ref"'


def _matches_valid_short_ref_in_text(text: str, *, english: bool) -> list[tuple[int, int]]:
    pattern = _EN_SHORT_REF_RE if english else _ZH_SHORT_REF_RE
    spans: list[tuple[int, int]] = []
    for m in pattern.finditer(text):
        s, e = m.span()
        tok = text[s:e]
        if len(tok) > MAX_NOWRAP_VISIBLE_CHARS:
            continue
        if s > 0 and text[s - 1] in "/_.-\\":
            continue
        if e < len(text) and text[e] in "/_\\":
            continue
        if not english:
            prev_slice = text[max(0, s - 4) : s]
            if tok.startswith("表") and _ZH_COMPOUND_BIAO_PREFIX_RE.search(prev_slice):
                continue
            if tok.startswith("图") and _ZH_COMPOUND_TU_PREFIX_RE.search(prev_slice):
                continue
        spans.append((s, e))
    return spans


def _protect_cross_tag_short_refs(html_body: str, *, english: bool) -> str:
    """Atomically wrap cross-tag short references (e.g. '公式 <code>(0-11)</code>', 'Eq. <code>0-14</code>', '<code>图 0</code>～<code>图 4</code>')."""
    patterns = _EN_CROSS_TAG_REF_RES if english else _ZH_CROSS_TAG_REF_RES
    cur = html_body
    for cross_re in patterns:
        parser = _NowrapProtectedRangeParser(cur, protect_anchors=True, protect_inline_code=False)
        parser.feed(cur)
        parser.finalize()
        zone_masked = _mask_char_ranges(cur, parser.protected_ranges + parser.comment_ranges)
        out: list[str] = []
        cursor = 0
        for m in cross_re.finditer(zone_masked):
            start, end = m.span()
            if "\x00" in m.group(0):
                continue
            raw = cur[start:end]
            if "tutorial-nowrap-ref" in raw or not _is_balanced_inline_html(raw):
                continue
            vis = unescape(HTML_TAG_RE.sub("", raw)).strip()
            if not vis or len(vis) > MAX_NOWRAP_VISIBLE_CHARS:
                continue
            if _INLINE_CODE_DISQUALIFY_RE.search(vis):
                continue
            if not _matches_valid_short_ref_in_text(vis, english=english):
                continue
            out.append(cur[cursor:start])
            out.append(f'<span class="tutorial-nowrap-ref">{raw}</span>')
            cursor = end
        if cursor > 0:
            out.append(cur[cursor:])
            cur = "".join(out)
    return cur


def _protect_inline_code_short_refs(html_body: str, *, english: bool) -> str:
    """Protect short references inside inline <code>...</code> (outside <pre>) without touching real code/CLI/math."""
    parser = _NowrapProtectedRangeParser(html_body, protect_anchors=True, protect_inline_code=False)
    parser.feed(html_body)
    parser.finalize()
    zone_masked = _mask_char_ranges(html_body, parser.protected_ranges + parser.comment_ranges)
    out: list[str] = []
    cursor = 0
    for m in _INLINE_CODE_ELEM_RE.finditer(zone_masked):
        start, end = m.span()
        if "\x00" in m.group(0):
            continue
        attrs = html_body[m.start("attrs") : m.end("attrs")]
        body = html_body[m.start("body") : m.end("body")]
        if HTML_TAG_RE.search(body):
            continue
        vis = unescape(body).strip()
        if not vis or _INLINE_CODE_DISQUALIFY_RE.search(vis):
            continue
        if len(vis) <= MAX_NOWRAP_VISIBLE_CHARS:
            if not _matches_valid_short_ref_in_text(vis, english=english):
                continue
            out.append(html_body[cursor:start])
            out.append(f"<code{_add_nowrap_class_to_attrs(attrs)}>{body}</code>")
            cursor = end
        elif "&" not in body:
            sub_spans = _matches_valid_short_ref_in_text(body, english=english)
            if not sub_spans:
                continue
            pieces: list[str] = []
            sub_cur = 0
            for s, e in sub_spans:
                pieces.append(body[sub_cur:s])
                pieces.append(f'<span class="tutorial-nowrap-ref">{body[s:e]}</span>')
                sub_cur = e
            pieces.append(body[sub_cur:])
            out.append(html_body[cursor:start])
            out.append(f"<code{attrs}>{''.join(pieces)}</code>")
            cursor = end
    if cursor == 0:
        return html_body
    out.append(html_body[cursor:])
    return "".join(out)


def _wrap_unmasked_anchor_matches(
    html_body: str,
    anchor_re: re.Pattern[str],
    *,
    check_zh_compound_prefix: bool = False,
) -> str:
    parser = _NowrapProtectedRangeParser(html_body, protect_anchors=False)
    parser.feed(html_body)
    parser.finalize()
    zone_masked = _mask_char_ranges(html_body, parser.protected_ranges + parser.comment_ranges)
    out: list[str] = []
    cursor = 0
    for m in anchor_re.finditer(zone_masked):
        start, end = m.span()
        if "\x00" in m.group(0):
            continue
        raw = html_body[start:end]
        if check_zh_compound_prefix and raw.startswith("图"):
            prev_slice = zone_masked[max(0, start - 4) : start]
            if _ZH_COMPOUND_TU_PREFIX_RE.search(prev_slice):
                continue
        visible = unescape(HTML_TAG_RE.sub("", raw))
        if len(visible) > MAX_NOWRAP_VISIBLE_CHARS:
            continue
        out.append(html_body[cursor:start])
        out.append(f'<span class="tutorial-nowrap-ref">{raw}</span>')
        cursor = end
    if cursor == 0:
        return html_body
    out.append(html_body[cursor:])
    return "".join(out)


def _protect_prefixed_anchor_refs(html_body: str, *, english: bool) -> str:
    """Bind prefix words ('Eqs. ', 'Figure ', '图 ', '公式/式 '), multi-anchor ranges, and sub-figure '(a)' suffixes."""
    anchor_re = _EN_PREFIXED_ANCHOR_REF_RE if english else _ZH_PREFIXED_ANCHOR_REF_RE
    stage = _wrap_unmasked_anchor_matches(
        html_body,
        anchor_re,
        check_zh_compound_prefix=not english,
    )
    stage = _wrap_unmasked_anchor_matches(stage, _BARE_ANCHOR_RANGE_REF_RE)
    return _wrap_unmasked_anchor_matches(stage, _ANCHOR_SUBFIG_SUFFIX_REF_RE)


_EQ_RANGE_MAX_VISIBLE_CHARS = max(MAX_NOWRAP_VISIBLE_CHARS, 28)
_EQ_RANGE_SEP_PAT = r"\s*(?:[～~–—\-]|&ndash;|&mdash;)\s*"
_EQ_ANCHOR_TAG_PAT = (
    r'<a\b[^>]*\bclass=(?:"[^"]*\beq-ref\b[^"]*"|\'[^\']*\beq-ref\b[^\']*\')[^>]*>[^<]{1,24}</a>'
)
_EQ_HYPHEN_PAREN_NUM_PAT = r"(?:\(\d{1,2}[a-z]?[-–—]\d{1,3}[a-z]?\)|（\d{1,2}[a-z]?[-–—]\d{1,3}[a-z]?）)"
_EQ_ANY_PAREN_NUM_PAT = r"(?:\(\d{1,2}[a-z]?(?:[-–—]\d{1,3}[a-z]?)?\)|（\d{1,2}[a-z]?(?:[-–—]\d{1,3}[a-z]?)?）)"
_EQ_PREFIX_PAT = r"(?:公式|(?<!公)式|(?<![A-Za-z0-9_\-])(?:Eqs?\.?|Equations?))"
_EQ_UNWRAPPED_RANGE_RE = re.compile(
    r"(?:" + _EQ_PREFIX_PAT + r"[ \t\u00a0]*)?"
    + _EQ_ANCHOR_TAG_PAT
    + _EQ_RANGE_SEP_PAT
    + r"(?:" + _EQ_ANCHOR_TAG_PAT + r"|" + _EQ_HYPHEN_PAREN_NUM_PAT + r")"
)
_EQ_LEFT_SPAN_CONTENT_RE = re.compile(
    r"^(?:"
    + r"(?:" + _EQ_PREFIX_PAT + r"[ \t\u00a0]*)?" + _EQ_ANCHOR_TAG_PAT
    + r"|"
    + _EQ_PREFIX_PAT + r"[ \t\u00a0]*" + _EQ_ANY_PAREN_NUM_PAT
    + r")$"
)
_EQ_SPAN_OPEN = '<span class="tutorial-nowrap-ref">'
_EQ_SPAN_CLOSE = "</span>"
_EQ_HALF_WRAPPED_RANGE_RE = re.compile(
    r'<span class="tutorial-nowrap-ref">(?P<left>(?:[^<]|<a\b[^>]*>[^<]*</a>){1,260})</span>'
    r"(?P<sep>" + _EQ_RANGE_SEP_PAT + r")"
    r"(?P<right>"
    + _EQ_ANCHOR_TAG_PAT
    + r"|"
    + _EQ_HYPHEN_PAREN_NUM_PAT
    + r'|<span class="tutorial-nowrap-ref">(?:'
    + _EQ_ANCHOR_TAG_PAT
    + r"|"
    + _EQ_HYPHEN_PAREN_NUM_PAT
    + r")</span>"
    + r")"
)


def _protect_eq_ref_ranges(html_body: str) -> str:
    """Keep cross-anchor and partially-linked equation ranges inside one non-nested tutorial-nowrap-ref span."""
    if "eq-ref" not in html_body:
        return html_body

    # Pass A: wrap unwrapped cross-anchor (`<a> ～ <a>`) and anchor+plain-number (`<a> ～ (13-15)`) ranges.
    parser_a = _NowrapProtectedRangeParser(html_body, protect_anchors=False)
    parser_a.feed(html_body)
    parser_a.finalize()
    masked_a = _mask_char_ranges(html_body, parser_a.protected_ranges + parser_a.comment_ranges)
    out_a: list[str] = []
    cursor_a = 0
    for m in _EQ_UNWRAPPED_RANGE_RE.finditer(masked_a):
        start, end = m.span()
        if "\x00" in m.group(0):
            continue
        raw = html_body[start:end]
        if "tutorial-nowrap-ref" in raw:
            continue
        vis = unescape(HTML_TAG_RE.sub("", raw))
        if len(vis) > _EQ_RANGE_MAX_VISIBLE_CHARS:
            continue
        out_a.append(html_body[cursor_a:start])
        out_a.append(f"{_EQ_SPAN_OPEN}{raw}{_EQ_SPAN_CLOSE}")
        cursor_a = end
    cur = html_body if cursor_a == 0 else ("".join(out_a) + html_body[cursor_a:])

    # Pass B: merge half-wrapped equation ranges (e.g. `<span ...>式 (13-12)</span> ～ <a class="eq-ref">(13-15)</a>`
    # or `<span ...>Eqs. <a class="eq-ref">(13-4)</a></span>–(13-11b)`) into a single non-nested nowrap span.
    if "tutorial-nowrap-ref" not in cur:
        return cur
    parser_b = _NowrapProtectedRangeParser(
        cur, protect_anchors=False, protect_nowrap_spans=False
    )
    parser_b.feed(cur)
    parser_b.finalize()
    masked_b = _mask_char_ranges(cur, parser_b.protected_ranges + parser_b.comment_ranges)
    out_b: list[str] = []
    cursor_b = 0
    for m in _EQ_HALF_WRAPPED_RANGE_RE.finditer(masked_b):
        start, end = m.span()
        if "\x00" in m.group(0):
            continue
        left = cur[m.start("left") : m.end("left")]
        sep = cur[m.start("sep") : m.end("sep")]
        right = cur[m.start("right") : m.end("right")]
        if not _EQ_LEFT_SPAN_CONTENT_RE.fullmatch(left):
            continue
        if right.startswith(_EQ_SPAN_OPEN) and right.endswith(_EQ_SPAN_CLOSE):
            right = right[len(_EQ_SPAN_OPEN) : -len(_EQ_SPAN_CLOSE)]
        merged = f"{left}{sep}{right}"
        if "tutorial-nowrap-ref" in merged:
            continue
        vis = unescape(HTML_TAG_RE.sub("", merged))
        if len(vis) > _EQ_RANGE_MAX_VISIBLE_CHARS:
            continue
        out_b.append(cur[cursor_b:start])
        out_b.append(f"{_EQ_SPAN_OPEN}{merged}{_EQ_SPAN_CLOSE}")
        cursor_b = end
    if cursor_b == 0:
        return cur
    out_b.append(cur[cursor_b:])
    return "".join(out_b)


_TABLE_CELL_RE = re.compile(r"(<(?:td|th)\b[^>]*>)(.*?)(</(?:td|th)>)", re.S | re.I)
_TABLE_TIME_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:(?<!\d)[+\-\u2212])?\d+(?:\.\d+)?[ \t\u00a0]*(?:ms|s)\b(?![A-Za-z0-9_])"
)


def _protect_table_time_units(html_body: str) -> str:
    """Wrap numeric millisecond/second quantities inside <td>/<th> in tutorial-nowrap-ref to prevent awkward splits."""
    if "<td" not in html_body.lower() and "<th" not in html_body.lower():
        return html_body

    def _wrap_cell(cell_match: re.Match) -> str:
        open_tag, inner, close_tag = cell_match.group(1), cell_match.group(2), cell_match.group(3)
        if not _TABLE_TIME_UNIT_RE.search(inner):
            return cell_match.group(0)

        # 1. Protect inline <code> time quantities inside table cells
        cur = inner
        if "<code" in cur.lower():
            parser_c = _NowrapProtectedRangeParser(cur, protect_anchors=True, protect_inline_code=False)
            parser_c.feed(cur)
            parser_c.finalize()
            masked_c = _mask_char_ranges(cur, parser_c.protected_ranges + parser_c.comment_ranges)
            out_c: list[str] = []
            cursor_c = 0
            for m in _INLINE_CODE_ELEM_RE.finditer(masked_c):
                start, end = m.span()
                if "\x00" in m.group(0):
                    continue
                attrs = cur[m.start("attrs") : m.end("attrs")]
                body = cur[m.start("body") : m.end("body")]
                if HTML_TAG_RE.search(body):
                    continue
                vis = unescape(body).strip()
                if not vis or _INLINE_CODE_DISQUALIFY_RE.search(vis) or not _TABLE_TIME_UNIT_RE.search(vis):
                    continue
                if len(vis) <= MAX_NOWRAP_VISIBLE_CHARS and _TABLE_TIME_UNIT_RE.fullmatch(vis):
                    out_c.append(cur[cursor_c:start])
                    out_c.append(f"<code{_add_nowrap_class_to_attrs(attrs)}>{body}</code>")
                    cursor_c = end
                elif "&" not in body:
                    sub_matches = list(_TABLE_TIME_UNIT_RE.finditer(body))
                    if not sub_matches:
                        continue
                    pieces: list[str] = []
                    sub_cur = 0
                    for sm in sub_matches:
                        s, e = sm.span()
                        if e - s > MAX_NOWRAP_VISIBLE_CHARS:
                            continue
                        pieces.append(body[sub_cur:s])
                        pieces.append(f'<span class="tutorial-nowrap-ref">{body[s:e]}</span>')
                        sub_cur = e
                    if sub_cur == 0:
                        continue
                    pieces.append(body[sub_cur:])
                    out_c.append(cur[cursor_c:start])
                    out_c.append(f"<code{attrs}>{''.join(pieces)}</code>")
                    cursor_c = end
            if cursor_c > 0:
                out_c.append(cur[cursor_c:])
                cur = "".join(out_c)

        # 2. Protect plain-text time quantities inside table cells (outside code/tags/math/existing nowrap)
        parser = _NowrapProtectedRangeParser(cur, protect_anchors=True, protect_inline_code=True)
        parser.feed(cur)
        parser.finalize()
        base_masked = _mask_char_ranges(cur, parser.protected_ranges + parser.tag_ranges)
        masked = _mask_char_ranges(base_masked, _masked_math_ranges(base_masked))
        out: list[str] = []
        cursor = 0
        for m in _TABLE_TIME_UNIT_RE.finditer(masked):
            start, end = m.span()
            raw = cur[start:end]
            if len(raw) > MAX_NOWRAP_VISIBLE_CHARS or "\x00" in m.group(0) or HTML_TAG_RE.search(raw):
                continue
            out.append(cur[cursor:start])
            out.append(f'<span class="tutorial-nowrap-ref">{raw}</span>')
            cursor = end
        if cursor > 0:
            out.append(cur[cursor:])
            cur = "".join(out)
        return f"{open_tag}{cur}{close_tag}"

    return _TABLE_CELL_RE.sub(_wrap_cell, html_body)


# A4 text column is 174 mm; a <pre> loses ~24 px to padding/border. Menlo advances
# 0.602 em, and CJK fallback glyphs advance ~1 em (~1.66 Latin columns).
_FIT_PRE_BLOCK_RE = re.compile(r"(<pre)((?:\s[^>]*)?)(>)(.*?)(</pre>)", re.DOTALL)
_PRE_TEXT_COLUMN_PX = 600.0   # measured page column minus a safety margin for glyph-width variance
_PRE_MONO_ADVANCE_EM = 0.602
_PRE_CJK_COLUMNS = 1.66
_PRE_FIT_MAX_PX = 11.3  # the compact <details> pre size; never enlarge beyond it
_PRE_FIT_MIN_PX = 9.0   # readability floor (~6.75 pt)
_PRE_FIT_TRIGGER_COLS = 80  # start shrinking early; a line this wide can already wrap at 11.3 px


def _pre_display_columns(inner_html: str) -> float:
    """Widest line of a <pre> body, in Latin-column units (tags stripped, entities decoded)."""
    text = unescape(re.sub(r"<[^>]+>", "", inner_html))
    widest = 0.0
    for line in text.splitlines():
        cols = sum(
            _PRE_CJK_COLUMNS if unicodedata.east_asian_width(ch) in ("W", "F") else 1.0
            for ch in line.expandtabs(4)
        )
        widest = max(widest, cols)
    return widest


def fit_pdf_pre_blocks(html_body: str) -> str:
    """Shrink over-wide <pre> blocks so aligned ASCII diagrams stay on one line each.

    Blocks that still exceed the column at the readability floor keep the normal
    pre-wrap fallback; those are rewritten at the source instead.
    """
    if not html_body or "<pre" not in html_body:
        return html_body

    def _fit(m: re.Match[str]) -> str:
        head, attrs, close, inner, tail = m.groups()
        cols = _pre_display_columns(inner)
        if cols <= _PRE_FIT_TRIGGER_COLS:
            return m.group(0)
        px = _PRE_TEXT_COLUMN_PX / (_PRE_MONO_ADVANCE_EM * cols)
        px = round(max(_PRE_FIT_MIN_PX, min(_PRE_FIT_MAX_PX, px)), 2)
        style = f"font-size: {px}px; line-height: 1.4;"
        style_m = re.search(r'\sstyle="([^"]*)"', attrs)
        if style_m:
            merged = style_m.group(1).rstrip("; ") + "; " + style
            attrs = attrs[: style_m.start()] + f' style="{merged}"' + attrs[style_m.end():]
        else:
            attrs = attrs + f' style="{style}"'
        return f"{head}{attrs}{close}{inner}{tail}"

    return _FIT_PRE_BLOCK_RE.sub(_fit, html_body)


def protect_code_arrows(html_body: str) -> str:
    """Keep ASCII arrows (->, -->, =>) in inline code from breaking between '-' and '>'.

    Only text nodes inside inline <code> are rewritten, so code that already holds
    nested tags (for example a no-break span from an earlier stage) is still covered.
    """
    if not html_body or "&gt;" not in html_body:
        return html_body
    arrow_re = re.compile(r"(?:-{1,2}|=)&gt;")
    inline_code_re = re.compile(r"(<code\b[^>]*>)(.*?)(</code>)", re.DOTALL)

    def _wrap_text(text: str) -> str:
        return arrow_re.sub(lambda a: f'<span class="tutorial-nowrap-ref">{a.group(0)}</span>', text)

    def _wrap_code(m: re.Match[str]) -> str:
        head, inner, tail = m.groups()
        if not arrow_re.search(inner):
            return m.group(0)
        # Split into tags and text; wrap arrows in text nodes outside an existing nowrap span.
        parts = re.split(r"(<[^>]+>)", inner)
        depth = 0
        out: list[str] = []
        for part in parts:
            if part.startswith("<"):
                if re.match(r'<span\b[^>]*tutorial-nowrap-ref', part):
                    depth += 1
                elif part.startswith("</span") and depth:
                    depth -= 1
                out.append(part)
            else:
                out.append(part if depth else _wrap_text(part))
        return head + "".join(out) + tail

    pieces = re.split(r"(<pre\b[^>]*>.*?</pre>)", html_body, flags=re.DOTALL | re.IGNORECASE)
    for idx in range(0, len(pieces), 2):  # even indexes are outside any <pre>
        pieces[idx] = inline_code_re.sub(_wrap_code, pieces[idx])
    return "".join(pieces)


def protect_pdf_short_references(html_body: str, *, english: bool = False) -> str:
    """Wrap compact short chapter/section/gate/appendix/code tokens in tutorial-nowrap-ref."""
    if not html_body:
        return html_body
    cur = _protect_cross_tag_short_refs(html_body, english=english)
    cur = _protect_inline_code_short_refs(cur, english=english)

    parser = _NowrapProtectedRangeParser(cur)
    parser.feed(cur)
    parser.finalize()
    base_masked = _mask_char_ranges(cur, parser.protected_ranges + parser.tag_ranges)
    masked = _mask_char_ranges(base_masked, _masked_math_ranges(base_masked))
    pattern = _EN_SHORT_REF_RE if english else _ZH_SHORT_REF_RE

    out: list[str] = []
    cursor = 0
    for m in pattern.finditer(masked):
        start, end = m.span()
        raw = cur[start:end]
        if len(raw) > MAX_NOWRAP_VISIBLE_CHARS or "\x00" in m.group(0) or HTML_TAG_RE.search(raw):
            continue
        if not english:
            prev_slice = masked[max(0, start - 4) : start]
            if raw.startswith("表") and _ZH_COMPOUND_BIAO_PREFIX_RE.search(prev_slice):
                continue
            if raw.startswith("图") and _ZH_COMPOUND_TU_PREFIX_RE.search(prev_slice):
                continue
        out.append(cur[cursor:start])
        out.append(f'<span class="tutorial-nowrap-ref">{raw}</span>')
        cursor = end
    stage1 = cur if cursor == 0 else ("".join(out) + cur[cursor:])
    stage2 = _protect_prefixed_anchor_refs(stage1, english=english)
    stage2 = _protect_eq_ref_ranges(stage2)
    return _protect_table_time_units(stage2)


_MISQUOTED_CODE_MATH_RE = re.compile(r"<code>([^<>\n$]{2,96})</code>")
_TEX_MATH_MACRO_RE = re.compile(
    r"\\(?:mathbf|boldsymbol|mathcal|mathrm|alpha|beta|gamma|theta|lambda|mu|sigma|omega|varepsilon|"
    r"frac|dfrac|tfrac|sum_|prod_|int_|leq|geq|"
    r"Delta|Gamma|Lambda|Omega|Phi|Pi|Psi|Sigma|Theta)(?![A-Za-z])"
)
_PRE_BLOCK_RE = re.compile(r"<pre\b[^>]*>.*?</pre>", re.S | re.I)


def _unwrap_misquoted_inline_code_math(html_body: str) -> str:
    """Convert misquoted inline `<code>...</code>` pure-LaTeX fragments (outside <pre>) into `$...$`."""
    if "<code>" not in html_body or "\\" not in html_body:
        return html_body
    pre_ranges = [(m.start(), m.end()) for m in _PRE_BLOCK_RE.finditer(html_body)]
    p_starts = [a for a, _ in pre_ranges]
    p_ends = [b for _, b in pre_ranges]

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(p_starts, p_ends, match.start()):
            return match.group(0)
        inner = match.group(1).strip()
        if not inner or not _TEX_MATH_MACRO_RE.search(inner):
            return match.group(0)
        # Skip real shell/code snippets (paths, flags, quotes, semicolons, CJK prose)
        if re.search(r"['\"`;]|--[A-Za-z]|/[\w.-]+|[\u4e00-\u9fff]", inner):
            return match.group(0)
        return f"${inner}$"

    return _MISQUOTED_CODE_MATH_RE.sub(repl, html_body)


def _strip_math_for_plain_card(text: str) -> str:
    """Strip inline TeX delimiters and Markdown formatting for plain-language glossary cards."""
    s = re.sub(r"\$\$(.+?)\$\$|\$([^$]+?)\$|\\\((.+?)\\\)", "", text, flags=re.S)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _truncate_glossary_plain(text: str, *, english: bool) -> str:
    cleaned = _strip_math_for_plain_card(text)
    if english:
        words = cleaned.split()
        if len(words) <= 28:
            return cleaned
        return " ".join(words[:28]).rstrip(",;:-") + "…"
    if len(cleaned) <= 42:
        return cleaned
    return cleaned[:41].rstrip("，；、：") + "…"


def render_series_map_page(
    manifest: dict,
    volume: str,
    *,
    english: bool = False,
) -> str:
    """Render Page 2 Series Map dynamically supporting both 9-volume (v3) and 12-volume (v4) editions."""
    vol = normalize_pdf_volume(volume, manifest)
    cur_theme = _resolve_volume_theme(vol, manifest)
    cur_spec = _lookup_volume_spec(manifest, vol)
    cur_title = str(
        cur_spec.get("title_en" if english else "title_zh")
        or cur_theme.get("default_title_en" if english else "default_title_zh", vol)
    )
    lang_flag = "en" if english else "zh"
    vol_keys = active_or_default_volume_keys(manifest)
    is_classic_9 = tuple(vol_keys) == NINE_VOLUME_KEYS

    def _card(vkey: str) -> str:
        t = _resolve_volume_theme(vkey, manifest)
        s = _lookup_volume_spec(manifest, vkey)
        slug = str(s.get("slug") or t["slug"])
        code = str(s.get("volume_code") or t.get("running_code") or slug)
        title = str(s.get("title_en" if english else "title_zh") or t["default_title_en" if english else "default_title_zh"])
        rng = str(s.get("range_en" if english else "range_zh") or t.get("range_en" if english else "range_zh") or code)
        desc = str(s.get("summary_en" if english else "summary_zh") or t.get("summary_en" if english else "summary_zh") or "")
        is_cur = vkey == vol
        cur_cls = " is-current" if is_cur else ""
        badge = (
            f'<span class="series-map-badge">{"THIS VOLUME" if english else "当前本册"}</span>'
            if is_cur
            else f'<span class="series-map-range">{escape(rng)}</span>'
        )
        return (
            f'<div class="series-map-card series-map-card--{escape(slug)}{cur_cls}">'
            f'<div class="series-map-card-top"><span class="series-map-code">{escape(code)}</span>{badge}</div>'
            f'<p class="series-map-title">{escape(title)}</p>'
            f'<p class="series-map-desc">{escape(desc)}</p>'
            "</div>"
        )

    if is_classic_9:
        tier1_keys = ["vol0_beginner_ramp"]
        tier2_keys = [
            "vol1_perception_asr",
            "vol2_thinker_brain",
            "vol3_duplex_agent_serving",
            "vol4_training_rl_safety",
            "vol5_datasets_benchmarks",
        ]
        tier3_keys = [
            "vol6_electives_gen_spatial",
            "vol7_workbook_appendices",
            "vol8_handbooks_workshops",
        ]
        page_cls = "series-map-page"
        tier2_grid_cls = "series-map-grid series-map-grid--tier2"
        tier3_grid_cls = "series-map-grid series-map-grid--tier3"
    else:
        tier1_keys = [k for k in vol_keys[:1]]
        remaining = list(vol_keys[1:])
        tier3_keys = [
            k
            for k in remaining
            if any(
                tok in f"{k} {(_lookup_volume_spec(manifest, k).get('slug') or '')}".lower()
                for tok in ("elective", "workbook", "appendix", "appendices", "handbook", "workshop")
            )
            or bool(_lookup_volume_spec(manifest, k).get("include_exercise_books"))
            or bool(_lookup_volume_spec(manifest, k).get("research_handbooks"))
        ]
        if not tier3_keys and len(remaining) >= 3:
            tier3_keys = remaining[-3:]
        tier3_set = set(tier3_keys)
        tier2_keys = [k for k in remaining if k not in tier3_set]
        page_cls = "series-map-page series-map-page--v4" if len(vol_keys) >= 10 else "series-map-page"
        tier2_grid_cls = (
            "series-map-grid series-map-grid--tier2-v4"
            if len(tier2_keys) > 6
            else "series-map-grid series-map-grid--tier2"
        )
        tier3_grid_cls = (
            "series-map-grid series-map-grid--tier3-v4"
            if len(tier3_keys) == 4
            else "series-map-grid series-map-grid--tier3"
        )

    tier1_html = "".join(_card(k) for k in tier1_keys)
    tier2_html = "".join(_card(k) for k in tier2_keys)
    tier3_html = "".join(_card(k) for k in tier3_keys)

    def _code_of(vkey: str) -> str:
        s = _lookup_volume_spec(manifest, vkey)
        t = _resolve_volume_theme(vkey, manifest)
        return str(s.get("volume_code") or t.get("running_code") or t.get("slug") or vkey)

    n_vols = len(vol_keys)
    is_v4_series = n_vols >= 12 or _is_v4_pdf_active(manifest)
    t2_first = _code_of(tier2_keys[0]) if tier2_keys else "Vol.1"
    t2_last = _code_of(tier2_keys[-1]) if tier2_keys else "Vol.5"
    t3_first = _code_of(tier3_keys[0]) if tier3_keys else "Vol.6"
    t3_last = _code_of(tier3_keys[-1]) if tier3_keys else "Vol.8"

    if english:
        series_en = "TWELVE-VOLUME SERIES MAP" if n_vols == 12 else ("NINE-VOLUME SERIES MAP" if n_vols == 9 else f"{n_vols}-VOLUME SERIES MAP")
        series_h2_en = "Twelve-Volume Series Map" if n_vols == 12 else ("Nine-Volume Series Map" if n_vols == 9 else f"{n_vols}-Volume Series Map")
        ed_en = "EDITION 4.0" if is_v4_series else "EDITION 3.0"
        head_html = (
            '<div class="series-map-head">'
            f'<p class="series-map-kicker">{ed_en} · {series_en}</p>'
            f'<h2>{series_h2_en} · You Are Reading: {escape(cur_title)}</h2>'
            "</div>"
        )
        t1_lbl = "Tier 1 · Beginner Ramp (Zero DSP Prerequisites)"
        t2_lbl = f"Tier 2 · Core Algorithm & Production Track ({t2_first} → {t2_last})"
        t2_flow = (
            "Recommended dependency flow: Vol.0 → Vol.1 → Vol.2 → Vol.3; Vol.1–3 → Vol.4 → Vol.5."
            if is_classic_9
            else f"Recommended dependency flow: {_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → {t2_first} → … → {t2_last} → {t3_first}–{t3_last}."
        )
        t3_lbl = f"Tier 3 · Electives & Desk Reference Volumes ({t3_first} – {t3_last})"
        routes_html = (
            '<div class="series-map-routes">'
            "<p><strong>Zero-Prerequisite Ramp:</strong> Vol.0 (00–00c) → Vol.1 (Ch01–09) → Vol.2 → Vol.3</p>"
            "<p><strong>LLM / Backend Builder:</strong> Vol.0 (00c) → Vol.1 (Ch06–07) → Vol.3 (Ch17–22) → Vol.8 (HB-07)</p>"
            f"<p><strong>Tech Lead &amp; Production:</strong> Vol.0 (00a) → Vol.4 (Ch24/27–28) → Vol.5 (Ch31) · "
            f"Download other volumes: <code>python3 scripts/download_pdfs.py --vol volX --lang {lang_flag}</code></p>"
            "</div>"
            if is_classic_9
            else (
                '<div class="series-map-routes">'
                f"<p><strong>Zero-Prerequisite Ramp:</strong> {_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → {t2_first} → {t2_last}</p>"
                f"<p><strong>LLM / Backend Builder:</strong> {_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → ASR / Duplex / Agent / Serving volumes → {t3_last}</p>"
                f"<p><strong>Download Other Volumes:</strong> <code>python3 scripts/download_pdfs.py --vol volX --lang {lang_flag}</code> (all {n_vols} volumes)</p>"
                "</div>"
            )
        )
    else:
        zh_cnt = {9: "九册", 12: "十二册"}.get(n_vols, f"{n_vols} 册")
        ed_zh = "EDITION 4.0" if is_v4_series else "EDITION 3.0"
        head_html = (
            '<div class="series-map-head">'
            f'<p class="series-map-kicker">{ed_zh} · 全书{zh_cnt}位置坐标图</p>'
            f'<h2>全书{zh_cnt}位置坐标图 · 你当前正在阅读：{escape(cur_title)}</h2>'
            "</div>"
        )
        t1_lbl = "第一阶 · 零基础入门热身（不要求信号与系统）"
        t2_lbl = f"第二阶 · 核心工程与算法主线（{t2_first} ～ {t2_last}）"
        t2_flow = (
            "知识依赖流向：Vol.0 → Vol.1 → Vol.2 → Vol.3；Vol.1–3 → Vol.4 → Vol.5。"
            if is_classic_9
            else f"知识依赖流向：{_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → {t2_first} → … → {t2_last}；按需查阅 {t3_first}～{t3_last}。"
        )
        t3_lbl = f"第三阶 · 选修专题与案头工具书（{t3_first} ～ {t3_last}）"
        routes_html = (
            '<div class="series-map-routes">'
            "<p><strong>零基础入门：</strong>Vol.0（00～00c）→ Vol.1（Ch01～09）→ Vol.2 → Vol.3</p>"
            "<p><strong>LLM / 后端老兵：</strong>Vol.0（00c）→ Vol.1（Ch06～07）→ Vol.3（Ch17～22）→ Vol.8（HB-07）</p>"
            f"<p><strong>技术负责人 / 业务落地：</strong>Vol.0（00a）→ Vol.4（Ch24/27～28）→ Vol.5（Ch31）· "
            f"补下其余分卷：<code>python3 scripts/download_pdfs.py --vol volX --lang {lang_flag}</code></p>"
            "</div>"
            if is_classic_9
            else (
                '<div class="series-map-routes">'
                f"<p><strong>零基础入门：</strong>{_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → {t2_first} → {t2_last}</p>"
                f"<p><strong>LLM / 后端老兵：</strong>{_code_of(tier1_keys[0]) if tier1_keys else 'Vol.0'} → 听觉识别 / 全双工与智能体 / 流式推理卷 → {t3_last}</p>"
                f"<p><strong>补下其余分卷：</strong><code>python3 scripts/download_pdfs.py --vol volX --lang {lang_flag}</code>（全套 {n_vols} 册）</p>"
                "</div>"
            )
        )

    return (
        f'<section class="{page_cls}" id="series-map" data-current-volume="{escape(vol)}">'
        f"{head_html}"
        f'<div class="series-map-tier"><p class="series-map-tier-label">{escape(t1_lbl)}</p>'
        f'<div class="series-map-grid series-map-grid--tier1">{tier1_html}</div></div>'
        f'<div class="series-map-tier"><p class="series-map-tier-label">{escape(t2_lbl)}</p>'
        f'<div class="{tier2_grid_cls}">{tier2_html}</div>'
        f'<p class="series-map-flow">{escape(t2_flow)}</p></div>'
        f'<div class="series-map-tier"><p class="series-map-tier-label">{escape(t3_lbl)}</p>'
        f'<div class="{tier3_grid_cls}">{tier3_html}</div></div>'
        f"{routes_html}"
        "</section>\n"
    )


def render_volume_top18_glossary_page(
    manifest: dict,
    volume: str,
    *,
    english: bool = False,
    root: Path = ROOT,
    glossary_data: dict | None = None,
) -> str:
    """Render a fixed 1-page 2x9 Top 18 glossary quick-reference card when multi-volume is active and 18 ranked terms exist."""
    vol = normalize_pdf_volume(volume, manifest)
    vol_theme = _resolve_volume_theme(vol, manifest)
    vol_spec = _lookup_volume_spec(manifest, vol)
    vol_slug = str(vol_spec.get("slug") or vol_theme.get("slug") or vol)
    vol_code = str(vol_spec.get("volume_code") or vol_theme.get("running_code") or vol_slug)
    accent = str(vol_theme.get("accent") or "#1B4978")

    data = glossary_data
    if data is None:
        gpath = Path(root) / "schema" / "glossary_ssot.json"
        if not gpath.is_file():
            return ""
        data = json.loads(gpath.read_text(encoding="utf-8"))
    terms = data.get("terms") if isinstance(data, dict) else None
    if not isinstance(terms, list):
        return ""

    matched: list[tuple[int, dict]] = []
    match_keys = {vol, vol_slug, vol_code}
    for term in terms:
        if not isinstance(term, dict):
            continue
        if str(term.get("volume") or "") not in match_keys:
            continue
        rank = term.get("top18_rank")
        if isinstance(rank, int) and not isinstance(rank, bool) and 1 <= rank <= 18:
            matched.append((rank, term))

    if len(matched) != 18:
        return ""
    matched.sort(key=lambda pair: pair[0])

    cards: list[str] = []
    for rank, term in matched:
        name = str(term.get("term_en" if english else "term_zh") or term.get("term_en") or term.get("term_zh") or "").strip()
        abbrev = str(term.get("abbrev") or "").strip()
        if abbrev and abbrev.lower() not in name.lower():
            name = f"{name} ({abbrev})"
        sec = str(term.get("canonical_chapter") or "").strip()
        raw_plain = str(
            term.get("plain_en" if english else "plain_zh")
            or term.get("definition_en" if english else "definition_zh")
            or ""
        )
        plain = _truncate_glossary_plain(raw_plain, english=english)
        sec_html = f'<span class="vol-glossary-sec">{escape(sec)}</span>' if sec else ""
        cards.append(
            f'<article class="vol-glossary-card" style="border-left-color: {escape(accent)};">'
            f'<p class="vol-glossary-term">{rank:02d}. {escape(name)}{sec_html}</p>'
            f'<p class="vol-glossary-plain">{escape(plain)}</p>'
            "</article>"
        )

    heading = (
        f"{vol_code} · Top 18 Core Terms Quick-Reference Card"
        if english
        else f"{vol_code} · 本册 Top 18 核心术语速查卡"
    )
    subtitle = (
        "Plain-language zero-formula summary synced with schema/glossary_ssot.json."
        if english
        else "纯白话无公式速查卡片，与 schema/glossary_ssot.json 单源同步。"
    )
    end_banner = monograph_end_banner(manifest, english=english, volume=vol)
    return (
        f'<section class="vol-glossary-card-page vol-glossary-card-page--{escape(vol_slug)}" '
        f'id="vol-top18-glossary" data-pdf-volume="{escape(vol)}">'
        f'<div class="vol-glossary-head" style="border-bottom-color: {escape(accent)};">'
        f"<h2>{escape(heading)}</h2>"
        f'<p class="vol-glossary-sub">{escape(subtitle)}</p>'
        "</div>"
        f'<div class="vol-glossary-grid">{"".join(cards)}</div>'
        f'<p class="vol-glossary-footer">{escape(end_banner)}</p>'
        "</section>\n"
    )


def build_combined_html_for_edition(
    build_date: str,
    manifest: dict | None = None,
    *,
    english: bool = False,
    digest: str | None = None,
    extra_css: str = "",
    volume: str = DEFAULT_PDF_VOLUME,
) -> tuple[str, list[dict]]:
    """Shared combined-HTML monograph builder for Chinese and English A4 tagged PDFs (3-volume, 9-volume, legacy)."""
    cfg = manifest or load_manifest()
    vol = normalize_pdf_volume(volume, cfg)
    docs = resolve_volume_documents(cfg, vol, english=english)
    source_digest_val = (
        digest if digest is not None else pdf_source_digest(cfg, volume=vol, english=english)
    )
    ch_id_by_file = {doc["file"]: doc["anchor"] for doc in docs if doc["kind"] == "chapter"}
    in_volume_by_path = {doc["path"].resolve(): doc["anchor"] for doc in docs}
    all_doc_site_urls = _build_all_doc_site_map(cfg, english=english)
    end_banner = monograph_end_banner(cfg, english=english, volume=vol)

    outline: list[dict] = []
    chapter_blocks: list[str] = []

    # Pass 1: Render and anchor equations & figures across all documents in this volume
    staged_docs: list[tuple[dict[str, Any], str]] = []
    all_eq_targets: dict[str, str] = {}
    all_fig_targets: dict[str, str] = {}
    for doc in docs:
        doc_anchor = doc["anchor"]
        md_path: Path = doc["path"]
        online_url = f"{PUBLISHED_PAGES_BASE}{doc['site_rel']}"
        raw_md = expand_ecosystem_slices(md_path.read_text(encoding="utf-8"), english=english)
        body_html = render_markdown(raw_md)
        body_html = _unwrap_misquoted_inline_code_math(body_html)
        body_html = enhance_callouts(body_html)
        body_html = strip_per_chapter_chrome(body_html)
        body_html = sanitize_pdf_sim_embed_cards(body_html, english=english)
        body_html = degrade_pdf_audio_and_demos(body_html, site_base_url=online_url, english=english)
        body_html = strip_pdf_audio_placeholders(body_html)
        assert_no_live_media_in_pdf_html(body_html)
        body_html = _promote_anchor_name_to_id(body_html)
        body_html = _normalize_pdf_media_srcs(body_html, source_path=md_path, english=english)
        body_html = transform_pdf_details_for_volume(
            body_html, volume=vol, online_url=online_url, english=english, manifest=cfg
        )
        body_html, eq_ids = anchor_numbered_equations(body_html)
        body_html, fig_map = anchor_pdf_figures(body_html, english=english)
        for eq_id in eq_ids:
            all_eq_targets.setdefault(eq_id, f"{doc_anchor}-{eq_id}")
        for fig_key, fig_id in fig_map.items():
            all_fig_targets.setdefault(fig_key, f"{doc_anchor}-{fig_id}")
        staged_docs.append((doc, body_html))

    # Pass 2: Link equations & figures, prefix document IDs, build 3-level outline, rewrite links.
    for pos, (doc, body_html) in enumerate(staged_docs):
        doc_anchor = doc["anchor"]
        md_path = doc["path"]
        body_html = link_equation_references(body_html, all_eq_targets, english=english)
        body_html = link_figure_references(body_html, all_fig_targets, english=english)
        body_html = _prefix_explicit_ids(body_html, doc_anchor)

        code_ranges = _html_code_and_tag_ranges(body_html, include_tags=False)
        c_starts = [a for a, _ in code_ranges]
        c_ends = [b for _, b in code_ranges]
        used_ids = {
            m.group(2)
            for m in ID_ATTR_RE.finditer(body_html)
            if not _inside_sorted_ranges(c_starts, c_ends, m.start())
        }
        seen_local: Counter = Counter()
        h2_children: list[dict] = []
        current_h2: dict | None = None
        h1_assigned = False

        def assign_h(match: re.Match) -> str:
            nonlocal current_h2, h1_assigned
            if _inside_sorted_ranges(c_starts, c_ends, match.start()):
                return match.group(0)
            level = int(match.group(1))
            attrs = match.group(2)
            inner = match.group(3)
            label_html = plain_text(inner)
            existing_m = ID_ATTR_RE.search(attrs)
            if level == 1 and not h1_assigned:
                h1_assigned = True
                used_ids.add(doc_anchor)
                clean_attrs = ID_ATTR_RE.sub("", attrs)
                return f'<h1 id="{doc_anchor}"{clean_attrs}>{inner}</h1>'
            if existing_m:
                hid = existing_m.group(2)
            else:
                local_used = {
                    uid.removeprefix(f"{doc_anchor}-")
                    for uid in used_ids
                    if uid.startswith(f"{doc_anchor}-")
                }
                local_id = pdf_heading_id(level, inner, seen_local, local_used)
                hid = f"{doc_anchor}-{local_id}"
                used_ids.add(hid)
            if level == 2:
                node = {"id": hid, "title": label_html, "children": []}
                h2_children.append(node)
                current_h2 = node
            elif level == 3 and current_h2 is not None:
                current_h2["children"].append({"id": hid, "title": label_html})
            if existing_m:
                return f"<h{level}{attrs}>{inner}</h{level}>"
            return f'<h{level} id="{hid}"{attrs}>{inner}</h{level}>'

        body_html = HEADING_HTML_RE.sub(assign_h, body_html)
        body_html = normalize_heading_hierarchy(body_html)
        body_html = _rewrite_pdf_links(
            body_html,
            ch_id_by_file,
            ch_anchor=doc_anchor,
            source_path=md_path,
            english=english,
            in_volume_by_path=in_volume_by_path,
            all_doc_site_urls=all_doc_site_urls,
        )
        if english:
            body_html = rewrite_en_figure_srcs(body_html)
        body_html = protect_pdf_short_references(body_html, english=english)
        body_html = fit_pdf_pre_blocks(body_html)
        body_html = protect_code_arrows(body_html)
        if pos == len(docs) - 1:
            body_html = append_book_end(body_html, end_banner)

        outline.append(
            {
                "id": doc_anchor,
                "title": doc["title"],
                "part": doc["part"],
                "children": h2_children,
            }
        )
        sec_id_attr = "" if h1_assigned else f' id="{doc_anchor}"'
        chapter_blocks.append(
            f'<section class="chap"{sec_id_attr} data-chapter-id="{doc["id"]}" data-doc-kind="{doc["kind"]}">\n'
            f"{body_html}\n</section>"
        )

    # Compact 2-level printed TOC (Part headers + H1 Chapter + H2 Section); full 3-level PDF bookmarks remain in `outline`.
    toc_heading = "Table of Contents" if english else "目录"
    toc_lines = [f'<section class="toc-page"><h2>{toc_heading}</h2><ul class="toc-list">']
    last_part = ""
    for item in outline:
        part_label = str(item.get("part") or "").strip()
        if part_label and part_label != last_part:
            toc_lines.append(f'<li class="toc-part">{escape(part_label)}</li>')
            last_part = part_label
        toc_lines.append(
            f'<li class="toc-l1"><a href="#{item["id"]}"><strong>{escape(item["title"])}</strong></a></li>'
        )
        for sec in item["children"]:
            toc_lines.append(f'<li class="toc-l2"><a href="#{sec["id"]}">{toc_label(sec["title"])}</a></li>')
    toc_lines.append("</ul></section>")
    toc_html = protect_pdf_short_references("".join(toc_lines), english=english)

    chapters_joined = "\n".join(chapter_blocks)
    chapters_joined = _fallback_missing_internal_fragments(
        chapters_joined, {doc["anchor"] for doc in docs}
    )
    # Chrome only emits named destinations (/Dests) for IDs referenced by at least one <a href="#...">
    ref_code_ranges = _html_code_and_tag_ranges(chapters_joined, include_tags=False)
    rc_starts = [a for a, _ in ref_code_ranges]
    rc_ends = [b for _, b in ref_code_ranges]
    real_ids: list[str] = []
    seen_real: set[str] = set()
    for m in ID_ATTR_RE.finditer(chapters_joined):
        if _inside_sorted_ranges(rc_starts, rc_ends, m.start()):
            continue
        ident = m.group(2)
        if ident not in seen_real:
            seen_real.add(ident)
            real_ids.append(ident)
    anchor_refs = (
        '<div class="pdf-anchor-references" aria-hidden="true">'
        + "".join(f'<a href="#{ident}">.</a>' for ident in real_ids)
        + "</div>"
    )

    pdf_math_js = PDF_MATH_SCRIPT.read_text(encoding="utf-8")
    inline_js = INLINE_LAYOUT_SCRIPT.read_text(encoding="utf-8")
    lang_attr = "en" if english else "zh-CN"
    vol_theme = _resolve_volume_theme(vol, cfg)
    vol_manifest_cfg = _lookup_volume_spec(cfg, vol)
    vol_slug = str(vol_manifest_cfg.get("slug") or vol_theme["slug"])
    vol_title_zh = str(vol_manifest_cfg.get("title_zh") or vol_theme["default_title_zh"])
    vol_title_en = str(vol_manifest_cfg.get("title_en") or vol_theme["default_title_en"])
    doc_title = (
        f"{cfg['title_en']} — {vol_title_en}"
        if english and vol != "legacy"
        else (f"{cfg['title_zh']} — {vol_title_zh}" if vol != "legacy" else (cfg["title_en"] if english else cfg["title_zh"]))
    )
    cutoff = edition_cutoff_date(cfg)
    style_text = f"{PDF_CSS}\n{extra_css}" if extra_css else PDF_CSS
    v3_on = _is_multi_volume_pdf(cfg)
    v4_on = _is_v4_pdf_active(cfg)
    retired_names = {Path(k).name for k in retired_lab_redirects(cfg).keys()} if v3_on else set()
    n_labs = len([l for l in authored_labs(cfg) if Path(str(l.get("file") or "")).name not in retired_names])
    n_sims = len(
        [
            s
            for s in cfg.get("micro_simulators", [])
            if s.get("authored") and Path(str(s.get("file") or "")).name not in retired_names
        ]
    )
    n_ch = sum(1 for d in docs if d["kind"] == "chapter")
    n_hb = sum(1 for d in docs if d["kind"] == "handbook")
    n_ex = sum(1 for d in docs if d["kind"] == "exercise")
    n_cap = sum(1 for d in docs if d["kind"] == "capstone")
    edition_label_en = (
        "EDITION 4.0 · HARDCOVER A4 PRINT"
        if v4_on
        else ("EDITION 3.0 · HARDCOVER A4 PRINT" if v3_on else "EDITION 2.0 · HARDCOVER A4 PRINT")
    )
    edition_label_zh = (
        "EDITION 4.0 · A4 精装出版级"
        if v4_on
        else ("EDITION 3.0 · A4 精装出版级" if v3_on else "EDITION 2.0 · A4 精装出版级")
    )
    cover_classes = f"cover cover--{vol} cover--{vol_slug}" if vol_slug != vol else f"cover cover--{vol}"

    if english:
        scope_parts = []
        if n_ch:
            scope_parts.append(f"{n_ch} chapters/appendices")
        if n_hb:
            scope_parts.append(f"{n_hb} source-code handbooks")
        if n_ex:
            scope_parts.append(f"{n_ex} exercise workbooks")
        if n_cap:
            scope_parts.append("system-design capstones (16 CAPs)")
        scope_desc = " + ".join(scope_parts)
        cover_html = (
            f'<section class="{cover_classes}">\n'
            '  <div class="cover-ribbon">\n'
            f'    <span class="cover-ribbon-badge">{escape(vol_theme["badge_en"])}</span>\n'
            f'    <span class="cover-ribbon-series">{edition_label_en}</span>\n'
            '  </div>\n'
            '  <div class="cover-body">\n'
            f'    <p class="cover-kicker">{escape(vol_theme["kicker_en"])}</p>\n'
            f'    <h1>{escape(cfg["title_en"])}</h1>\n'
            f'    <p class="cover-sub">{escape(cfg["title_zh"])}</p>\n'
            f'    <div class="cover-vol-title">{escape(vol_title_en)}</div>\n'
            '    <div class="cover-meta">\n'
            f'      <div>Volume Scope: <strong>{escape(scope_desc)}</strong> (paired with {n_labs + n_sims} interactive browser tools: {n_labs} labs + {n_sims} micro-simulators)</div>\n'
            f'      <div>Build Date: {escape(build_date)} · Source Digest: <code>{source_digest_val}</code></div>\n'
            f'      <div><strong>Information Cutoff: {escape(cutoff)}</strong>. Research and API updates reflect this edition. Benchmark results and cost examples retain their original conditions.</div>\n'
            f'      <div>Online Edition &amp; Repository: <a href="{PUBLISHED_PAGES_BASE}site_en/">Online Course Site (EN)</a> (<code>{PUBLISHED_PAGES_BASE}site_en/</code>) · <a href="{REPO_HOME_URL}">GitHub Repository</a> (<code>{REPO_HOME_URL}</code>)</div>\n'
            f'      <div>License: Code MIT | Prose &amp; Figures CC BY-NC-SA 4.0 | Bundled third-party runtimes &amp; real audio retain original licenses (see <a href="{REPO_BLOB_BASE}THIRD_PARTY.md"><code>THIRD_PARTY.md</code></a>)</div>\n'
            '    </div>\n'
            '  </div>\n'
            '</section>'
        )
    else:
        scope_parts = []
        if n_ch:
            scope_parts.append(f"{n_ch} 篇核心章/附录")
        if n_hb:
            scope_parts.append(f"{n_hb} 篇源码实战手册")
        if n_ex:
            scope_parts.append(f"{n_ex} 册独立习题解析")
        if n_cap:
            scope_parts.append("16 道系统设计大题全集")
        scope_desc = " + ".join(scope_parts)
        cover_html = (
            f'<section class="{cover_classes}">\n'
            '  <div class="cover-ribbon">\n'
            f'    <span class="cover-ribbon-badge">{escape(vol_theme["badge_zh"])}</span>\n'
            f'    <span class="cover-ribbon-series">{edition_label_zh}</span>\n'
            '  </div>\n'
            '  <div class="cover-body">\n'
            f'    <p class="cover-kicker">{escape(vol_theme["kicker_zh"])}</p>\n'
            f'    <h1>{escape(cfg["title_zh"])}</h1>\n'
            f'    <p class="cover-sub">{escape(cfg["title_en"])}</p>\n'
            f'    <div class="cover-vol-title">{escape(vol_title_zh)}</div>\n'
            '    <div class="cover-meta">\n'
            f'      <div>本卷收录：<strong>{escape(scope_desc)}</strong>（配套 {n_labs + n_sims} 枚离线交互工具：{n_labs} 个综合实验室 + {n_sims} 枚章节微模拟器）</div>\n'
            f'      <div>构建日期：{escape(build_date)} · 源指纹：<code>{source_digest_val}</code></div>\n'
            f'      <div><strong>信息截止日期：{escape(cutoff)}</strong>。新增研究和接口变更按此日期核对。基准与成本示例沿用各自的数据、版本和测量条件。</div>\n'
            f'      <div>在线课程与开源仓库：<a href="{PUBLISHED_PAGES_BASE}site/">在线课程站（中文）</a>（<code>{PUBLISHED_PAGES_BASE}site/</code>）｜ <a href="{REPO_HOME_URL}">GitHub 开源仓库</a>（<code>{REPO_HOME_URL}</code>）</div>\n'
            f'      <div>许可协议：代码 MIT ｜ 正文与插图 CC BY-NC-SA 4.0 ｜ 第三方运行时与真实音频保留原许可（见 <a href="{REPO_BLOB_BASE}THIRD_PARTY.md"><code>THIRD_PARTY.md</code></a>）</div>\n'
            '    </div>\n'
            '  </div>\n'
            '</section>'
        )

    series_map_html = render_series_map_page(cfg, vol, english=english) if v3_on else ""
    top18_html = render_volume_top18_glossary_page(cfg, vol, english=english) if v3_on else ""

    page = (
        f'<!doctype html>\n<html lang="{lang_attr}" data-tutorial-print-layout="a4" data-pdf-volume="{vol}">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="omni-repo-root" content="..">\n'
        f'<meta name="tutorial-source-digest" content="{source_digest_val}">\n'
        f'<meta name="tutorial-build-date" content="{build_date}">\n'
        f"<title>{escape(doc_title)}</title>\n"
        f"<style>{style_text}</style>\n"
        f"<script>\n{inline_js}\n</script>\n"
        f"<script>\n{pdf_math_js}\n</script>\n"
        '<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>\n'
        "</head>\n<body>"
        f"{anchor_refs}\n"
        f"{cover_html}\n"
        f"{series_map_html}"
        f"{toc_html}\n"
        f"{chapters_joined}\n"
        f"{top18_html}"
        "</body>\n</html>\n"
    )
    assert_no_live_media_in_pdf_html(page)
    page = label_pdf_math_sources(page, check_tex_syntax=True, check_han_labels=True)
    validate_url_schemes(page)
    validate_combined_html_links(page)
    return page, outline


def build_combined_html(
    build_date: str,
    manifest: dict | None = None,
    *,
    volume: str = DEFAULT_PDF_VOLUME,
) -> tuple[str, list[dict]]:
    return build_combined_html_for_edition(build_date, manifest, english=False, volume=volume)


def find_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    mac_default = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_default.is_file():
        return str(mac_default)
    if os.name == "nt" or sys.platform.startswith("win"):
        win_roots = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        win_rel_bins = (
            Path("Google/Chrome/Application/chrome.exe"),
            Path("Chromium/Application/chrome.exe"),
            Path("Microsoft/Edge/Application/msedge.exe"),
        )
        for root_dir in win_roots:
            if not root_dir:
                continue
            for rel_bin in win_rel_bins:
                cand = Path(root_dir) / rel_bin
                if cand.is_file():
                    return str(cand)
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("Chrome binary not found; set CHROME_BIN to build PDF.")


_PDF_SAFE_ZH_SVG_REF_RE = re.compile(
    r'((?:src|href)=["\'])\.\./figures/(svg|papers)/([A-Za-z0-9_./-]+\.svg)(["\'])'
)


def _sanitize_zh_svg_fonts_for_pdf(svg_text: str) -> str:
    """Replace macOS PingFang/Songti CJK fonts that corrupt ToUnicode maps into Kangxi radicals."""
    safe_sans = "'STHeiti', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
    safe_mono = "'Menlo', 'Monaco', 'Consolas', 'STHeiti', monospace"
    out = svg_text.replace(
        "'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif",
        safe_sans,
    )
    out = out.replace(
        "'Songti SC', 'STSong', 'Noto Serif CJK SC', Georgia, serif",
        safe_sans,
    )
    out = out.replace(
        "'JetBrains Mono', 'SF Mono', 'Menlo', 'Consolas', monospace",
        safe_mono,
    )
    # Match single-quoted, double-quoted, and unquoted PingFang SC / Songti SC / STSong declarations
    # while preserving surrounding XML/CSS quotes so font-family="PingFang SC" remains valid XML.
    out = re.sub(
        r"""(?i)(['"])(?:PingFang SC|Songti SC|STSong)\1|\b(?:PingFang SC|Songti SC|STSong)\b""",
        lambda m: f"{m.group(1)}STHeiti{m.group(1)}" if m.group(1) else "STHeiti",
        out,
    )
    return out


def print_pdf_with_chrome(html_path: Path, pdf_path: Path, timeout_sec: int = 1800) -> None:
    chrome = find_chrome()
    html_src = html_path.read_text(encoding="utf-8")
    svg_refs = sorted({(m.group(2), m.group(3)) for m in _PDF_SAFE_ZH_SVG_REF_RE.finditer(html_src)})
    svg_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    chrome_html = html_path
    temp_html_created = False
    try:
        if svg_refs:
            figures_root = (html_path.parent.parent / "figures").resolve()
            if figures_root.is_dir():
                svg_tmp_dir = tempfile.TemporaryDirectory(dir=html_path.parent, prefix=".svg-safe-")
                safe_dir = Path(svg_tmp_dir.name)
                copied: set[tuple[str, str]] = set()
                for subdir, rel_name in svg_refs:
                    src_file = (figures_root / subdir / rel_name).resolve()
                    try:
                        src_file.relative_to(figures_root)
                    except ValueError:
                        continue
                    if src_file.is_file():
                        dest_file = safe_dir / subdir / rel_name
                        dest_file.parent.mkdir(parents=True, exist_ok=True)
                        dest_file.write_text(
                            _sanitize_zh_svg_fonts_for_pdf(src_file.read_text(encoding="utf-8")),
                            encoding="utf-8",
                        )
                        copied.add((subdir, rel_name))
                if copied:
                    rel_dir = safe_dir.name
                    rewritten = _PDF_SAFE_ZH_SVG_REF_RE.sub(
                        lambda m: f"{m.group(1)}{rel_dir}/{m.group(2)}/{m.group(3)}{m.group(4)}"
                        if (m.group(2), m.group(3)) in copied
                        else m.group(0),
                        html_src,
                    )
                    with tempfile.NamedTemporaryFile(
                        dir=html_path.parent, prefix=".chrome-in-", suffix=".html", delete=False
                    ) as tmp_f:
                        chrome_html = Path(tmp_f.name)
                    chrome_html.write_text(rewritten, encoding="utf-8")
                    temp_html_created = True
        with tempfile.TemporaryDirectory(prefix="chrome-pdf-profile-") as udd:
            cmd = [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                f"--user-data-dir={udd}",
                "--no-pdf-header-footer",
                "--export-tagged-pdf",
                "--timeout=1500000",
                "--virtual-time-budget=180000",
                f"--print-to-pdf={pdf_path}",
                chrome_html.as_uri(),
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            start = time.monotonic()
            last_size = -1
            stable_since: float | None = None
            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        if rc != 0:
                            err = proc.stderr.read().decode("utf-8", "replace")
                            raise RuntimeError(f"Chrome exited with {rc}: {err[:500]}")
                        break
                    if pdf_path.is_file():
                        size = pdf_path.stat().st_size
                        if size > 1024 and size == last_size:
                            if stable_since is None:
                                stable_since = time.monotonic()
                            elif time.monotonic() - stable_since >= 8.0:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                break
                        else:
                            last_size = size
                            stable_since = None
                    if time.monotonic() - start > timeout_sec:
                        proc.kill()
                        raise TimeoutError(f"Chrome print-to-pdf timed out after {timeout_sec}s")
                    time.sleep(0.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        if temp_html_created:
            chrome_html.unlink(missing_ok=True)
        if svg_tmp_dir is not None:
            svg_tmp_dir.cleanup()
    if not pdf_path.is_file() or pdf_path.stat().st_size < 1024:
        raise RuntimeError("Chrome produced missing or empty PDF")
    with pdf_path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise RuntimeError("Chrome output is not a PDF")
        stream.seek(-1024, os.SEEK_END)
        if not stream.read().rstrip().endswith(b"%%EOF"):
            raise RuntimeError("Chrome returned a truncated PDF")


def verified_layout_space_font(font) -> bool:
    """Prove CID 0003 is a Unicode space (U+0020) with no TrueType outline and positive advance.

    Only the fixed Chrome Identity-H / CIDFontType2 / bfchar+bfrange form is accepted.
    Unsupported font contracts remain semantic content.
    """
    from fontTools.ttLib import TTFont, TTLibError

    try:
        font = font.get_object()
        if font.get("/Subtype") != "/Type0" or font.get("/Encoding") != "/Identity-H":
            return False
        descendants = font["/DescendantFonts"]
        if len(descendants) != 1:
            return False
        descendant = descendants[0].get_object()
        if descendant.get("/Subtype") != "/CIDFontType2" or descendant.get("/CIDToGIDMap") != "/Identity":
            return False
        default_width = descendant.get("/DW", 1000)
        if (
            isinstance(default_width, bool)
            or not isinstance(default_width, (int, float))
            or not math.isfinite(default_width)
        ):
            return False
        space_width = default_width
        widths = descendant.get("/W", [])
        if not isinstance(widths, list):
            return False
        position, intervals = 0, []
        while position < len(widths):
            first = widths[position]
            if (
                isinstance(first, bool)
                or not isinstance(first, int)
                or not 0 <= first <= 65535
                or position + 1 >= len(widths)
            ):
                return False
            next_value = widths[position + 1]
            if isinstance(next_value, list):
                if not next_value:
                    return False
                last = first + len(next_value) - 1
                values = next_value
                position += 2
                if first <= 3 <= last:
                    space_width = values[3 - first]
            else:
                last = next_value
                if isinstance(last, bool) or not isinstance(last, int) or position + 2 >= len(widths):
                    return False
                values = [widths[position + 2]]
                position += 3
                if first <= 3 <= last:
                    space_width = values[0]
            if not first <= last <= 65535:
                return False
            if any(not (last < lower or first > upper) for lower, upper in intervals):
                return False
            intervals.append((first, last))
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in values
            ):
                return False
        if space_width <= 0:
            return False
        cmap = font["/ToUnicode"].get_data()
        ranges = re.findall(rb"(\d+)\s+beginbfrange(.*?)endbfrange", cmap, re.S)
        if cmap.count(b"beginbfrange") != len(ranges):
            return False
        parsed_ranges = []
        range_mappings = []
        for count, block in ranges:
            rows = [line.strip() for line in block.splitlines() if line.strip()]
            if len(rows) != int(count):
                return False
            for row in rows:
                bounds = re.fullmatch(rb"<([0-9a-fA-F]{4})>\s*<([0-9a-fA-F]{4})>\s*<([0-9a-fA-F]{4})>", row)
                if bounds is None:
                    return False
                lower, upper, start = (int(value, 16) for value in bounds.groups())
                if lower > upper or start + (upper - lower) > 0xFFFF:
                    return False
                if any(not (upper < prev_lo or lower > prev_hi) for prev_lo, prev_hi in parsed_ranges):
                    return False
                parsed_ranges.append((lower, upper))
                if lower <= 3 <= upper:
                    range_mappings.append(f"{start + (3 - lower):04X}".encode("ascii"))
        char_mappings = [
            value.upper()
            for block in re.findall(rb"\d+\s+beginbfchar(.*?)endbfchar", cmap, re.S)
            for key, value in re.findall(rb"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", block)
            if int(key, 16) == 3
        ]
        if char_mappings + range_mappings != [b"0020"]:
            return False
        data = descendant["/FontDescriptor"]["/FontFile2"].get_data()
        with TTFont(BytesIO(data)) as embedded:
            glyph = embedded.getGlyphOrder()[3]
            return "glyf" in embedded and embedded["glyf"][glyph].numberOfContours == 0 and embedded["hmtx"][glyph][0] > 0
    except (KeyError, IndexError, ValueError, TypeError, OSError, TTLibError):
        return False


def _mark_orphan_layout_span_spaces(writer: PdfWriter) -> int:
    """Convert proven orphan /Span << /ActualText ( ) >> layout spaces to /Artifact /Layout."""
    proofs: dict[tuple[str, int], bool] = {}
    fixed_total = 0
    for page in writer.pages:
        raw_stream = page.get_contents()
        if raw_stream is None:
            continue
        raw_data = raw_stream.get_data()
        if b"/Span" not in raw_data or b"/ActualText" not in raw_data:
            continue
        content = ContentStream(raw_stream, writer)
        operations = content.operations
        font, font_stack, marks, replacements = None, [], [], []
        shown_fonts = {}
        balanced = True
        for index, (operands, operation) in enumerate(operations):
            if operation == b"q":
                font_stack.append(font)
            elif operation == b"Q":
                if not font_stack:
                    balanced = False
                    break
                font = font_stack.pop()
            elif operation == b"Tf":
                font = operands[0] if len(operands) == 2 else None
            elif operation == b"gs":
                font = None
            if operation == b"Tj":
                shown_fonts[index] = font
            if operation in (b"BDC", b"BMC"):
                props = operands[1] if operation == b"BDC" and len(operands) == 2 else None
                semantic = operands[0] == "/Artifact" or (isinstance(props, dict) and "/MCID" in props)
                protected = semantic or any(mark[2] for mark in marks)
                marks.append((index, props, protected))
            elif operation == b"EMC":
                if not marks:
                    balanced = False
                    break
                start, props, protected = marks.pop()
                if (
                    protected
                    or operations[start][0][0] != "/Span"
                    or not isinstance(props, dict)
                    or set(props) != {"/ActualText"}
                    or props["/ActualText"] != " "
                ):
                    continue
                block = operations[start + 1:index]
                if block and block[0][1] == b"Tf":
                    block = block[1:]
                if (
                    len(block) != 2
                    or block[0][1] not in (b"Tm", b"Td")
                    or len(block[0][0]) != (6 if block[0][1] == b"Tm" else 2)
                    or block[1][1] != b"Tj"
                    or len(block[1][0]) != 1
                    or getattr(block[1][0][0], "_original_bytes", None) != b"\x00\x03"
                ):
                    continue
                active_font = shown_fonts.get(index - 1)
                resource = page.get("/Resources", {}).get("/Font", {}).get(active_font)
                if resource is None:
                    continue
                resolved = resource.get_object()
                reference = getattr(resolved, "indirect_reference", None)
                key = ("indirect", reference.idnum) if reference else ("direct", id(resolved))
                if key not in proofs:
                    proofs[key] = verified_layout_space_font(resource)
                if proofs[key]:
                    replacements.append(start)
        if not balanced or marks or font_stack or not replacements:
            continue
        for start in replacements:
            operations[start] = (
                [NameObject("/Artifact"), DictionaryObject({NameObject("/Type"): NameObject("/Layout")})],
                b"BDC",
            )
        content.operations = operations
        stream = DecodedStreamObject()
        stream.set_data(pdf_content_bytes_losslessly(operations, writer))
        page[NameObject("/Contents")] = writer._add_object(stream.flate_encode(9))
        fixed_total += len(replacements)
    return fixed_total


def pdf_formula_paint_locations(node, *, in_table_header: bool = False) -> list[tuple[int, int]]:
    """Read Chrome's single paint MCID or repeated table-header /MCR paint references."""
    parent_page, content = node.get("/Pg"), node.get("/K")

    def location(page, mcid) -> tuple[int, int]:
        resolved = page.get_object() if hasattr(page, "get_object") else page
        reference = getattr(resolved, "indirect_reference", None)
        if reference is None or isinstance(mcid, bool) or not isinstance(mcid, int) or mcid < 0:
            raise ValueError("PDF formula is missing a valid page reference or MCID")
        return reference.idnum, int(mcid)

    if not isinstance(content, list):
        return [location(parent_page, content)]
    if not in_table_header or len(content) < 2:
        raise ValueError("Multiple paint locations are only permitted for repeated table-header formulas")
    locations = [location(parent_page, content[0])]
    for child in content[1:]:
        record = child.get_object() if hasattr(child, "get_object") else child
        if not isinstance(record, dict) or set(record) != {"/Type", "/Pg", "/MCID"} or record["/Type"] != "/MCR":
            raise ValueError("Repeated table-header formula contains a non-standard /MCR reference")
        locations.append(location(record["/Pg"], record["/MCID"]))
    if len({page for page, _ in locations}) != len(locations):
        raise ValueError("Repeated table-header formula painted twice on the same page")
    return locations


def tag_pdf_formulas(writer: PdfWriter, sources: list[dict[str, str]]) -> int:
    """Promote source-labelled MathJax SVG /Figure nodes to /Formula with /ActualText and /Alt.

    Verifies 100% source coverage, SHA-256 identity, MCID/ParentTree linkage, actual visible
    paint operators, and marks orphan verified contourless layout spaces as /Artifact /Layout.
    """
    expected = {item["id"]: item for item in sources}
    found: dict[str, DictionaryObject] = {}
    by_page: dict[int, dict[int, tuple[str, str]]] = {}

    def visit(value, in_table_header: bool = False) -> None:
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child, in_table_header)
            return
        if not isinstance(node, dict):
            return
        in_table_header = in_table_header or node.get("/S") == "/TH"
        alt = str(node.get("/Alt", ""))
        if alt.startswith("OMNI-MATH:"):
            match = re.fullmatch(r"OMNI-MATH:(\d{6}):([0-9a-f]{64}):(.+)", alt, re.S)
            if match is None or node.get("/S") != "/Figure":
                raise SystemExit(f"Invalid OMNI-MATH marker or role ({node.get('/S')}): {alt[:80]!r}")
            identity, digest, speech = match.groups()
            if re.search(r"[\u3400-\u9fff]", speech):
                raise SystemExit(f"PDF formula {identity}: untranslated CJK in English ActualText")
            if (
                identity not in expected
                or identity in found
                or digest != expected[identity]["sha256"]
                or not speech.strip()
            ):
                raise SystemExit(f"PDF formula missing, duplicated, or SHA-256 mismatch: {identity}")
            try:
                locations = pdf_formula_paint_locations(node, in_table_header=in_table_header)
            except ValueError as exc:
                raise SystemExit(f"Invalid PDF formula paint reference for {identity}: {exc}") from exc
            for page_id, mcid in locations:
                slots = by_page.setdefault(page_id, {})
                if mcid in slots:
                    raise SystemExit(f"Duplicate formula MCID {mcid} on page object {page_id}")
                slots[mcid] = (identity, speech)
            found[identity] = node
        if "/K" in node:
            visit(node["/K"], in_table_header)

    tree = writer.root_object.get("/StructTreeRoot")
    if tree is None:
        raise SystemExit("PDF missing /StructTreeRoot; cannot tag formulas")
    visit(tree)
    if set(found) != set(expected):
        missing = sorted(set(expected) - set(found))
        raise SystemExit(f"Incomplete PDF formula tagging: {len(found)}/{len(expected)}; missing {missing[:8]}")
    page_ids = {page.indirect_reference.idnum for page in writer.pages}
    if set(by_page) - page_ids:
        raise SystemExit("PDF formula references a page outside this document")

    parent_map: dict[int, object] = {}

    def _collect_parent_tree(number_tree) -> None:
        node = number_tree.get_object()
        numbers = node.get("/Nums", [])
        for i in range(0, len(numbers), 2):
            parent_map[int(numbers[i])] = numbers[i + 1].get_object()
        for child in node.get("/Kids", []):
            _collect_parent_tree(child)

    _collect_parent_tree(tree.get_object()["/ParentTree"])

    font_proofs: dict[tuple[str, int], bool] = {}
    layout_spaces = 0
    for page in writer.pages:
        slots = by_page.get(page.indirect_reference.idnum, {})
        if slots and "/StructParents" not in page:
            raise SystemExit("PDF formula page is missing /StructParents")
        parents = parent_map.get(int(page["/StructParents"])) if slots else None
        for mcid, (identity, _) in slots.items():
            if (
                not isinstance(parents, list)
                or mcid < 0
                or mcid >= len(parents)
                or parents[mcid].get_object().indirect_reference != found[identity].indirect_reference
            ):
                raise SystemExit(f"PDF formula MCID {mcid} does not match /ParentTree for {identity}")
        content = ContentStream(page.get_contents(), writer)
        stack: list[int | None] = []
        entries: dict[int, int] = {}
        paints: dict[int, int] = {}
        font, font_stack, corrected, page_spaces = None, [], [], 0
        for operands, operation in content.operations:
            if operation == b"q":
                font_stack.append(font)
            elif operation == b"Q":
                if not font_stack:
                    raise SystemExit("Unbalanced graphics state stack (q/Q) while tagging formulas")
                font = font_stack.pop()
            elif operation == b"Tf":
                font = operands[0] if len(operands) == 2 else None
            elif operation == b"gs":
                font = None
            if operation == b"BDC":
                props = operands[-1]
                mcid = props.get("/MCID") if isinstance(props, dict) else None
                stack.append(mcid)
                if mcid in slots:
                    entries[mcid] = entries.get(mcid, 0) + 1
                    operands[0] = NameObject("/Formula")
                    props[NameObject("/ActualText")] = TextStringObject(slots[mcid][1])
            elif operation == b"BMC":
                stack.append(None)
            elif operation == b"EMC":
                if not stack:
                    raise SystemExit("Unbalanced marked-content stack (BDC/EMC) while tagging formulas")
                stack.pop()
            elif operation in (b"f", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*", b"Do", b"Tj", b"TJ"):
                for mcid in stack:
                    if mcid in slots:
                        paints[mcid] = paints.get(mcid, 0) + 1
            if (
                operation == b"Tj"
                and not stack
                and len(operands) == 1
                and getattr(operands[0], "_original_bytes", None) == b"\x00\x03"
            ):
                resource = page.get("/Resources", {}).get("/Font", {}).get(font)
                if resource is not None:
                    resolved = resource.get_object()
                    reference = getattr(resolved, "indirect_reference", None)
                    key = ("indirect", reference.idnum) if reference else ("direct", id(resolved))
                    if key not in font_proofs:
                        font_proofs[key] = verified_layout_space_font(resource)
                    if font_proofs[key]:
                        corrected.extend([
                            ([NameObject("/Artifact"), DictionaryObject({NameObject("/Type"): NameObject("/Layout")})], b"BDC"),
                            (operands, operation),
                            ([], b"EMC"),
                        ])
                        page_spaces += 1
                        continue
            corrected.append((operands, operation))
        if stack or any(entries.get(mcid) != 1 or not paints.get(mcid) for mcid in slots):
            raise SystemExit("PDF formula structure lacks unique visible paint operations")
        if font_stack:
            raise SystemExit("Unclosed graphics state stack (q/Q) while tagging formulas")
        if not slots and not page_spaces:
            continue
        content.operations = corrected
        layout_spaces += page_spaces
        serialized = DecodedStreamObject()
        serialized.set_data(pdf_content_bytes_losslessly(content.operations, writer))
        page[NameObject("/Contents")] = writer._add_object(serialized.flate_encode(1))
        for mcid, (identity, speech) in slots.items():
            node = found[identity]
            node[NameObject("/T")] = TextStringObject("pdf-math-" + identity)
            node[NameObject("/S")] = NameObject("/Formula")
            node[NameObject("/Alt")] = TextStringObject(speech)
            node[NameObject("/ActualText")] = TextStringObject(speech)
            node[NameObject("/Lang")] = TextStringObject("en")
    writer.compress_identical_objects(remove_duplicates=False, remove_unreferenced=True)
    print(f"Tagged {len(found)}/{len(expected)} /Formula nodes with /ActualText (layout spaces marked: {layout_spaces})")
    return len(found)


_PDF_17_STANDARD_ROLES = frozenset({
    "/Document", "/Part", "/Art", "/Sect", "/Div", "/BlockQuote", "/Caption",
    "/TOC", "/TOCI", "/Index", "/NonStruct", "/Private",
    "/P", "/H", "/H1", "/H2", "/H3", "/H4", "/H5", "/H6",
    "/L", "/LI", "/Lbl", "/LBody",
    "/Table", "/TR", "/TH", "/TD", "/THead", "/TBody", "/TFoot",
    "/Span", "/Quote", "/Note", "/Reference", "/BibEntry", "/Code",
    "/Link", "/Annot", "/Ruby", "/Warichu",
    "/Figure", "/Formula", "/Form",
})
_ROLE_FALLBACK_MAP = {
    "/Strong": "/Span",
    "/Em": "/Span",
    "/Sub": "/Span",
    "/Sup": "/Span",
    "/Mark": "/Span",
    "/Strike": "/Span",
    "/Del": "/Span",
    "/Ins": "/Span",
    "/Title": "/H1",
    "/Main": "/Sect",
    "/Nav": "/Sect",
    "/Aside": "/Sect",
    "/Header": "/Sect",
    "/Footer": "/Sect",
    "/Details": "/Sect",
    "/Summary": "/P",
    "/DocumentFragment": "/Sect",
    "/Artifact": "/NonStruct",
}


def normalize_pdf_semantics(
    writer: PdfWriter,
    outline: list[dict],
    *,
    lang: str = "zh-CN",
    creator_tool: str = "scripts/build_pdf.py",
    default_title: str = "",
    author: str = "omni-language-model-tutorial contributors",
    aliases: dict[str, str] | None = None,
) -> dict[str, int]:
    """Repair Chrome PDF export semantic omissions for publication-grade accessibility.

    - Marks verified orphan layout spaces as /Artifact /Layout
    - Ensures /MarkInfo /Marked true, /Lang, and /ViewerPreferences /DisplayDocTitle true
    - Populates /StructTreeRoot /RoleMap for HTML5/Chrome roles (/Strong, /Em, etc.)
    - Wraps /LI list body children in /LBody while preserving MCIDs and ParentTree links
    - Sets /Tabs /S on all pages and populates /Contents descriptions on tagged /Link annotations
    - Writes valid UTF-8 XMP /Metadata packet (/Type /Metadata, /Subtype /XML)
    """
    english = lang.lower().startswith("en")
    orphan_spaces = _mark_orphan_layout_span_spaces(writer)

    mark_info = writer.root_object.get("/MarkInfo")
    mark_dict = mark_info.get_object() if mark_info is not None and hasattr(mark_info, "get_object") else DictionaryObject()
    if not isinstance(mark_dict, DictionaryObject):
        mark_dict = DictionaryObject()
    mark_dict[NameObject("/Marked")] = BooleanObject(True)
    writer.root_object[NameObject("/MarkInfo")] = mark_dict
    writer.root_object[NameObject("/Lang")] = TextStringObject(lang)

    vp = writer.root_object.get("/ViewerPreferences")
    vp_dict = vp.get_object() if vp is not None and hasattr(vp, "get_object") else DictionaryObject()
    if not isinstance(vp_dict, DictionaryObject):
        vp_dict = DictionaryObject()
    vp_dict[NameObject("/DisplayDocTitle")] = BooleanObject(True)
    writer.root_object[NameObject("/ViewerPreferences")] = vp_dict

    tree = writer.root_object.get("/StructTreeRoot")
    if tree is None:
        raise SystemExit("PDF missing /StructTreeRoot; cannot normalize semantics")
    tree = tree.get_object()
    role_map = tree.get("/RoleMap", DictionaryObject())
    role_map = role_map.get_object() if hasattr(role_map, "get_object") else role_map
    if not isinstance(role_map, DictionaryObject):
        role_map = DictionaryObject()
    for role in ("/Strong", "/Em"):
        if role in role_map and str(role_map[role]) != "/Span":
            raise SystemExit(f"PDF /RoleMap conflict for {role}: {role_map[role]}")
        role_map[NameObject(role)] = NameObject("/Span")

    lbody_added = 0
    seen_roles: set[str] = set()

    def visit(value) -> None:
        nonlocal lbody_added
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child)
            return
        if not isinstance(node, dict):
            return
        role = node.get("/S")
        if role is not None:
            seen_roles.add(str(role))
        if role == "/LI":
            children = node.get("/K", [])
            children = children if isinstance(children, list) else [children]
            resolved = [item.get_object() if hasattr(item, "get_object") else item for item in children]
            types = [str(item.get("/S")) if isinstance(item, dict) and "/S" in item else None for item in resolved]
            if any(kind not in ("/Lbl", "/LBody") for kind in types) and "/LBody" not in types:
                body_children = [item for item, kind in zip(children, types) if kind != "/Lbl"]
                if body_children:
                    body = DictionaryObject({
                        NameObject("/Type"): NameObject("/StructElem"),
                        NameObject("/S"): NameObject("/LBody"),
                        NameObject("/P"): node.indirect_reference,
                        NameObject("/K"): ArrayObject(body_children),
                    })
                    if "/Pg" in node:
                        body[NameObject("/Pg")] = node.raw_get("/Pg")
                    body_ref = writer._add_object(body)
                    for item in body_children:
                        item_obj = item.get_object() if hasattr(item, "get_object") else item
                        if isinstance(item_obj, dict):
                            item_obj[NameObject("/P")] = body_ref
                    labels = [item for item, kind in zip(children, types) if kind == "/Lbl"]
                    node[NameObject("/K")] = ArrayObject(labels + [body_ref])
                    lbody_added += 1
        if "/K" in node:
            visit(node["/K"])

    visit(tree.get("/K", []))

    for role in sorted(seen_roles):
        if role not in _PDF_17_STANDARD_ROLES and role not in role_map:
            mapped = _ROLE_FALLBACK_MAP.get(role, "/Span")
            role_map[NameObject(role)] = NameObject(mapped)
    tree[NameObject("/RoleMap")] = role_map

    real_targets = {str(key).removeprefix("/") for key in writer.named_destinations}
    titles: dict[str, str] = {}
    for ch in outline:
        titles[ch["id"]] = bookmark_plain_text(ch["title"])
        for sec in ch.get("children", []):
            titles[sec["id"]] = bookmark_plain_text(sec["title"])
            for sub in sec.get("children", []):
                titles[sub["id"]] = bookmark_plain_text(sub["title"])
    for alias, target in (aliases or {}).items():
        if target in titles:
            titles[alias] = titles[target]

    links_described = 0
    for page in writer.pages:
        page[NameObject("/Tabs")] = NameObject("/S")
        for reference in page.get("/Annots", []):
            annotation = reference.get_object()
            if (
                annotation.get("/Subtype") != "/Link"
                or "/StructParent" not in annotation
                or annotation.get("/Contents")
            ):
                continue
            action = annotation.get("/A", {})
            if hasattr(action, "get_object"):
                action = action.get_object()
            if isinstance(action, dict) and action.get("/S") == "/URI" and action.get("/URI"):
                uri = str(action["/URI"])
                description = ("Open external link: " if english else "打开外部链接：") + uri
            else:
                target = _extract_link_dest_name(annotation) or ""
                if target not in real_targets:
                    raise SystemExit(f"PDF internal link target missing from named destinations: {target!r}")
                resolved_target = (aliases or {}).get(target, target)
                if target in titles:
                    description = ("Jump to: " if english else "跳转到：") + titles[target]
                elif (ex_m := re.search(r"e\d{2}[a-z]?-\d{2}$", resolved_target, re.I)) is not None:
                    description = ("View exercise: " if english else "查看练习：") + ex_m.group(0).upper()
                elif (eq_m := re.search(r"eq-(\d+[a-z]?-\d+[a-z]?)$", resolved_target)) is not None:
                    description = (
                        f"Jump to: Equation ({eq_m.group(1)})" if english else f"跳转到：公式 ({eq_m.group(1)})"
                    )
                elif (fig_m := re.search(r"fig-(\d+[a-z]?)$", resolved_target)) is not None:
                    description = (
                        f"Jump to: Figure {fig_m.group(1)}" if english else f"跳转到：图 {fig_m.group(1)}"
                    )
                else:
                    description = ("Jump to section: " if english else "跳转到节：") + target
            annotation[NameObject("/Contents")] = TextStringObject(description)
            links_described += 1

    writer.pdf_header = "%PDF-1.7"
    producer_str = "omni-language-model-tutorial pypdf pipeline"
    info_meta = dict(writer.metadata or {})
    title_str = str(info_meta.get("/Title") or default_title)
    subject_str = str(info_meta.get("/Subject") or "")
    author_str = str(info_meta.get("/Author") or author)
    build_date_str = str(info_meta.get("/BuildDate") or "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", build_date_str):
        xmp_date = f"{build_date_str}T00:00:00Z"
        pdf_date = f"D:{build_date_str.replace('-', '')}000000Z"
    else:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        xmp_date = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        pdf_date = now_utc.strftime("D:%Y%m%d%H%M%SZ")
    writer.add_metadata({
        "/Producer": producer_str,
        "/Creator": creator_tool,
        "/CreationDate": pdf_date,
        "/ModDate": pdf_date,
    })
    attr_esc = lambda value: xml_escape(value, {'"': "&quot;"})
    desc_xml = (
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        + xml_escape(subject_str)
        + "</rdf:li></rdf:Alt></dc:description>"
        if subject_str
        else ""
    )
    writer.xmp_metadata = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:pdf="http://ns.adobe.com/pdf/1.3/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/" '
        f'xmp:CreatorTool="{attr_esc(creator_tool)}" '
        f'xmp:CreateDate="{attr_esc(xmp_date)}" '
        f'xmp:ModifyDate="{attr_esc(xmp_date)}" '
        f'pdf:Producer="{attr_esc(producer_str)}">'
        "<pdfuaid:part>1</pdfuaid:part>"
        '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
        + xml_escape(title_str)
        + "</rdf:li></rdf:Alt></dc:title>"
        + desc_xml
        + "<dc:creator><rdf:Seq><rdf:li>"
        + xml_escape(author_str)
        + "</rdf:li></rdf:Seq></dc:creator>"
        f"<dc:language><rdf:Bag><rdf:li>{xml_escape(lang)}</rdf:li></rdf:Bag></dc:language>"
        "</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    ).encode("utf-8")
    metadata = writer.root_object["/Metadata"]
    metadata[NameObject("/Type")] = NameObject("/Metadata")
    metadata[NameObject("/Subtype")] = NameObject("/XML")
    return {
        "orphan_spaces": orphan_spaces,
        "lbody_added": lbody_added,
        "links_described": links_described,
        "role_map_size": len(role_map),
    }


def heading_destination(reader: PdfReader, heading_id: str, *, destinations=None, page_by_idnum=None):
    """Resolve an exact printed HTML anchor from Chrome's PDF named destinations."""
    if destinations is None:
        destinations = reader.named_destinations
    matches = [destinations[key] for key in (heading_id, "/" + heading_id) if key in destinations]
    if not matches:
        raise SystemExit(f"PDF missing named destination for heading id={heading_id!r}")
    signatures = []
    for destination in matches:
        try:
            page_ref = destination.page
            if page_by_idnum is not None and hasattr(page_ref, "idnum") and page_ref.idnum in page_by_idnum:
                page = page_by_idnum[page_ref.idnum]
            else:
                page = reader.get_destination_page_number(destination)
        except Exception as exc:
            raise SystemExit(f"PDF named destination unresolvable: {heading_id!r}") from exc
        if page is None or not 0 <= page < len(reader.pages):
            raise SystemExit(f"PDF named destination out of range: {heading_id!r} -> {page}")
        signatures.append((page, tuple(destination.dest_array[1:])))
    if any(sig != signatures[0] for sig in signatures[1:]):
        raise SystemExit(f"Ambiguous PDF named destination: {heading_id!r}")
    return matches[0], signatures[0][0]


def add_bookmarks(writer: PdfWriter, reader: PdfReader, outline: list[dict]) -> tuple[int, int, int]:
    """Attach exact 3-level (H1/H2/H3) PDF outline bookmarks with clean Unicode titles and (page, y) destinations."""
    n_ch, n_sec, n_sub = 0, 0, 0
    destinations = reader.named_destinations
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }

    def add_heading(title: str, heading_id: str, parent=None):
        dest, page_idx = heading_destination(
            reader, heading_id, destinations=destinations, page_by_idnum=page_by_idnum
        )
        target = dest.dest_array
        return writer.add_outline_item(
            title=bookmark_plain_text(title),
            page_number=page_idx,
            parent=parent,
            fit=Fit(str(target[1]), tuple(target[2:])),
        )

    for ch in outline:
        ch_item = add_heading(ch["title"], ch["id"])
        n_ch += 1
        for sec in ch.get("children", []):
            sec_item = add_heading(sec["title"], sec["id"], parent=ch_item)
            n_sec += 1
            for sub in sec.get("children", []):
                add_heading(sub["title"], sub["id"], parent=sec_item)
                n_sub += 1
    return n_ch, n_sec, n_sub


DEFAULT_TOC_REG_FONT_ALIAS = "FOmniTocReg"
DEFAULT_TOC_BOLD_FONT_ALIAS = "FOmniTocBold"
DEFAULT_TOC_FIRST_CHAR = 32
DEFAULT_TOC_LAST_CHAR = 126
DEFAULT_TOC_RIGHT_X = 550.5  # Right-aligned TOC column inside A4 595.28pt (satisfies >=550pt clickable rect contract)
_TOC_STYLE_BY_LEVEL: dict[int, tuple[str, float]] = {
    1: (DEFAULT_TOC_BOLD_FONT_ALIAS, 9.6),
    2: (DEFAULT_TOC_REG_FONT_ALIAS, 9.0),
    3: (DEFAULT_TOC_REG_FONT_ALIAS, 8.6),
}


def _flatten_outline_items(
    outline: list[dict[str, Any]],
    *,
    max_level: int = 3,
) -> list[tuple[int, str, str]]:
    flat: list[tuple[int, str, str]] = []

    def _walk(items: list[dict[str, Any]], default_level: int) -> None:
        for item in items:
            level = max(1, min(3, int(item.get("level", default_level))))
            if level > max_level:
                continue
            item_id = str(item["id"]).lstrip("/")
            title = str(item.get("title", ""))
            flat.append((level, item_id, title))
            children = item.get("children")
            if children and level < max_level:
                _walk(children, min(3, level + 1))

    _walk(outline, 1)
    return flat


def _build_toc_tounicode_cmap(
    first_char: int = DEFAULT_TOC_FIRST_CHAR,
    last_char: int = DEFAULT_TOC_LAST_CHAR,
) -> bytes:
    cmap = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        f"<{first_char:02X}> <{last_char:02X}>\n"
        "endcodespacerange\n"
        "1 beginbfrange\n"
        f"<{first_char:02X}> <{last_char:02X}> <{first_char:04X}>\n"
        "endbfrange\n"
        "endcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n"
    )
    return cmap.encode("ascii")


def build_embedded_toc_font(
    writer: PdfWriter,
    font_path: Path,
    base_font: str,
    *,
    first_char: int = DEFAULT_TOC_FIRST_CHAR,
    last_char: int = DEFAULT_TOC_LAST_CHAR,
) -> tuple[IndirectObject, dict[int, int]]:
    """Convert read-only MathJax WOFF1 font to embedded /TrueType (/FontFile2 + /ToUnicode) in memory."""
    font_path = Path(font_path)
    with TTFont(font_path) as tt:
        tt.flavor = None
        buf = BytesIO()
        tt.save(buf)
        ttf_bytes = buf.getvalue()

        upm = float(tt["head"].unitsPerEm)
        scale = 1000.0 / upm
        hmtx = tt["hmtx"]
        cmap = tt.getBestCmap() or {}
        zero_glyph = cmap.get(ord("0"))
        default_w = round(hmtx[zero_glyph][0] * scale) if zero_glyph in hmtx.metrics else 500

        widths_by_cp: dict[int, int] = {}
        widths_list: list[NumberObject] = []
        for cp in range(first_char, last_char + 1):
            gname = cmap.get(cp)
            w = round(hmtx[gname][0] * scale) if (gname is not None and gname in hmtx.metrics) else default_w
            widths_by_cp[cp] = w
            widths_list.append(NumberObject(w))

        head = tt["head"]
        hhea = tt["hhea"]
        bbox = [
            round(head.xMin * scale),
            round(head.yMin * scale),
            round(head.xMax * scale),
            round(head.yMax * scale),
        ]
        ascent = round(hhea.ascent * scale)
        descent = round(hhea.descent * scale)
        cap_height = (
            round(tt["OS/2"].sCapHeight * scale)
            if "OS/2" in tt and getattr(tt["OS/2"], "sCapHeight", 0)
            else ascent
        )

    ff2_decoded = DecodedStreamObject()
    ff2_decoded.set_data(ttf_bytes)
    ff2_encoded = ff2_decoded.flate_encode()
    ff2_encoded[NameObject("/Length1")] = NumberObject(len(ttf_bytes))
    ff2_ref = writer._add_object(ff2_encoded)

    tu_decoded = DecodedStreamObject()
    tu_decoded.set_data(_build_toc_tounicode_cmap(first_char, last_char))
    tu_ref = writer._add_object(tu_decoded.flate_encode())

    font_name_obj = NameObject(f"/{base_font.lstrip('/')}")
    fd_ref = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/FontDescriptor"),
                NameObject("/FontName"): font_name_obj,
                NameObject("/Flags"): NumberObject(32),
                NameObject("/FontBBox"): ArrayObject([NumberObject(v) for v in bbox]),
                NameObject("/ItalicAngle"): NumberObject(0),
                NameObject("/Ascent"): NumberObject(ascent),
                NameObject("/Descent"): NumberObject(descent),
                NameObject("/CapHeight"): NumberObject(cap_height),
                NameObject("/StemV"): NumberObject(80),
                NameObject("/FontFile2"): ff2_ref,
            }
        )
    )
    font_ref = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/TrueType"),
                NameObject("/BaseFont"): font_name_obj,
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
                NameObject("/FirstChar"): NumberObject(first_char),
                NameObject("/LastChar"): NumberObject(last_char),
                NameObject("/Widths"): ArrayObject(widths_list),
                NameObject("/FontDescriptor"): fd_ref,
                NameObject("/ToUnicode"): tu_ref,
            }
        )
    )
    return font_ref, widths_by_cp


def _measure_toc_num_width(text: str, font_size: float, widths_by_cp: dict[int, int]) -> float:
    default_w = widths_by_cp.get(ord("0"), 500)
    return sum(widths_by_cp.get(ord(ch), default_w) for ch in text) * font_size / 1000.0


def _normalize_pdf_dest_name(raw_dest: Any) -> str | None:
    if raw_dest is None:
        return None
    if isinstance(raw_dest, IndirectObject):
        raw_dest = raw_dest.get_object()
    if isinstance(raw_dest, ByteStringObject):
        s = raw_dest.decode("utf-8", errors="ignore")
    elif isinstance(raw_dest, (NameObject, TextStringObject, str)):
        s = str(raw_dest)
    else:
        return None
    return s.lstrip("/") if s else None


def _extract_link_dest_name(annot: DictionaryObject) -> str | None:
    if annot.get("/Subtype") != "/Link":
        return None
    dest = annot.get("/Dest")
    if dest is not None:
        return _normalize_pdf_dest_name(dest)
    action = annot.get("/A")
    if isinstance(action, IndirectObject):
        action = action.get_object()
    if isinstance(action, DictionaryObject) and action.get("/S") == "/GoTo":
        return _normalize_pdf_dest_name(action.get("/D"))
    return None


def _collect_toc_page_indices(
    pages: Any,
    flat_outline: list[tuple[int, str, str]],
    dest_page_by_id: dict[str, int],
) -> list[int]:
    first_chap_page_idx = dest_page_by_id[flat_outline[0][1]]
    if first_chap_page_idx > 1:
        return list(range(1, first_chap_page_idx))
    target_ids = {item_id for _, item_id, _ in flat_outline}
    candidates: list[int] = []
    for p_idx in range(min(first_chap_page_idx + 1, len(pages))):
        annots = pages[p_idx].get("/Annots") or []
        if isinstance(annots, IndirectObject):
            annots = annots.get_object()
        for annot_ref in annots:
            annot = annot_ref.get_object() if isinstance(annot_ref, IndirectObject) else annot_ref
            if isinstance(annot, DictionaryObject) and _extract_link_dest_name(annot) in target_ids:
                candidates.append(p_idx)
                break
    return candidates


def _collect_grouped_toc_links(
    pages: Any,
    toc_page_indices: list[int],
    target_ids: set[str],
) -> dict[str, list[tuple[int, list[float], IndirectObject | None, DictionaryObject]]]:
    grouped: dict[str, list[tuple[int, list[float], IndirectObject | None, DictionaryObject]]] = {}
    for p_idx in toc_page_indices:
        annots = pages[p_idx].get("/Annots") or []
        if isinstance(annots, IndirectObject):
            annots = annots.get_object()
        for annot_entry in annots:
            if isinstance(annot_entry, IndirectObject):
                annot_ref: IndirectObject | None = annot_entry
                annot = annot_entry.get_object()
            else:
                annot_ref = None
                annot = annot_entry
            if not isinstance(annot, DictionaryObject):
                continue
            dest_name = _extract_link_dest_name(annot)
            if dest_name not in target_ids:
                continue
            rect_obj = annot.get("/Rect")
            if rect_obj is None or len(rect_obj) < 4:
                continue
            rect = [float(rect_obj[0]), float(rect_obj[1]), float(rect_obj[2]), float(rect_obj[3])]
            grouped.setdefault(dest_name, []).append((p_idx, rect, annot_ref, annot))
    return grouped


def _pick_toc_last_visual_line(
    entries: list[tuple[int, list[float], IndirectObject | None, DictionaryObject]],
    *,
    y_line_tol: float = 3.0,
) -> tuple[int, float, float, float, float, IndirectObject | None, DictionaryObject]:
    last_page_idx = max(e[0] for e in entries)
    on_last_page = [e for e in entries if e[0] == last_page_idx]
    min_y0 = min(e[1][1] for e in on_last_page)
    last_line = [e for e in on_last_page if e[1][1] <= min_y0 + y_line_tol]
    min_x0 = min(e[1][0] for e in last_line)
    max_x1 = max(e[1][2] for e in last_line)
    y0 = min(e[1][1] for e in last_line)
    y1 = max(e[1][3] for e in last_line)
    anchor = max(last_line, key=lambda e: e[1][2])
    return last_page_idx, min_x0, max_x1, y0, y1, anchor[2], anchor[3]


def _get_parent_tree_entry(parent_tree: DictionaryObject | None, key: int) -> Any:
    if parent_tree is None:
        return None

    def _search(node: DictionaryObject) -> Any:
        nums = node.get("/Nums")
        if nums is not None:
            if isinstance(nums, IndirectObject):
                nums = nums.get_object()
            for i in range(0, len(nums) - 1, 2):
                if int(nums[i]) == key:
                    return nums[i + 1]
        kids = node.get("/Kids")
        if kids is not None:
            if isinstance(kids, IndirectObject):
                kids = kids.get_object()
            for kid in kids:
                kid_obj = kid.get_object() if isinstance(kid, IndirectObject) else kid
                if isinstance(kid_obj, DictionaryObject):
                    res = _search(kid_obj)
                    if res is not None:
                        return res
        return None

    return _search(parent_tree)


def _max_parent_tree_key(parent_tree: DictionaryObject) -> int:
    max_k = -1

    def _walk_pt(node: DictionaryObject) -> None:
        nonlocal max_k
        nums = node.get("/Nums")
        if isinstance(nums, IndirectObject):
            nums = nums.get_object()
        if nums is not None:
            for i in range(0, len(nums) - 1, 2):
                max_k = max(max_k, int(nums[i]))
        kids = node.get("/Kids")
        if isinstance(kids, IndirectObject):
            kids = kids.get_object()
        if kids is not None:
            for kid in kids:
                kid_obj = kid.get_object() if isinstance(kid, IndirectObject) else kid
                if isinstance(kid_obj, DictionaryObject):
                    _walk_pt(kid_obj)

    _walk_pt(parent_tree)
    return max_k


def _find_rightmost_parent_tree_leaf_chain(
    parent_tree: DictionaryObject,
) -> list[DictionaryObject]:
    """Return the ancestor-to-leaf chain ending in the rightmost /Nums node (creating one if empty)."""
    chain = [parent_tree]
    cur = parent_tree
    while cur.get("/Nums") is None:
        kids = cur.get("/Kids")
        if isinstance(kids, IndirectObject):
            kids = kids.get_object()
        if not isinstance(kids, ArrayObject) or len(kids) == 0:
            cur[NameObject("/Nums")] = ArrayObject()
            break
        last_kid = kids[-1]
        last_obj = last_kid.get_object() if isinstance(last_kid, IndirectObject) else last_kid
        if not isinstance(last_obj, DictionaryObject):
            break
        chain.append(last_obj)
        cur = last_obj
    return chain


def _ensure_page_parent_array(
    writer: PdfWriter,
    page: DictionaryObject,
    struct_tree_root: DictionaryObject,
    parent_tree: DictionaryObject,
) -> ArrayObject | None:
    """Return or allocate the /ParentTree MCID ArrayObject for a TOC page (supports /Nums and /Kids)."""
    sp_val = page.get("/StructParents")
    if sp_val is not None:
        entry = _get_parent_tree_entry(parent_tree, int(sp_val))
        if isinstance(entry, IndirectObject):
            entry = entry.get_object()
        if isinstance(entry, ArrayObject):
            return entry
        return None
    chain = _find_rightmost_parent_tree_leaf_chain(parent_tree)
    leaf = chain[-1]
    nums = leaf.get("/Nums")
    if isinstance(nums, IndirectObject):
        nums = nums.get_object()
    if not isinstance(nums, ArrayObject):
        return None
    next_key_raw = struct_tree_root.get("/ParentTreeNextKey")
    next_key = max(
        int(next_key_raw) if next_key_raw is not None else 0,
        _max_parent_tree_key(parent_tree) + 1,
    )
    arr = ArrayObject()
    arr_ref = writer._add_object(arr)
    nums.extend([NumberObject(next_key), arr_ref])
    for node in chain:
        limits = node.get("/Limits")
        if isinstance(limits, IndirectObject):
            limits = limits.get_object()
        if isinstance(limits, ArrayObject) and len(limits) >= 2:
            low = min(int(limits[0]), next_key)
            high = max(int(limits[1]), next_key)
            node[NameObject("/Limits")] = ArrayObject([NumberObject(low), NumberObject(high)])
    struct_tree_root[NameObject("/ParentTreeNextKey")] = NumberObject(next_key + 1)
    page[NameObject("/StructParents")] = NumberObject(next_key)
    return arr


def _resolve_toc_span_parent(
    writer: PdfWriter,
    candidate_ref: IndirectObject | None,
    doc_struct_ref: IndirectObject | None,
) -> IndirectObject | None:
    """Return a PDF/UA-compliant parent StructElem for a TOC page-number /Span (never directly /LI)."""
    if isinstance(candidate_ref, IndirectObject):
        cand_obj = candidate_ref.get_object()
        if isinstance(cand_obj, DictionaryObject):
            if cand_obj.get("/S") != "/LI":
                return candidate_ref
            k_val = cand_obj.get("/K")
            if isinstance(k_val, IndirectObject):
                k_obj = k_val.get_object()
                if isinstance(k_obj, DictionaryObject) and k_obj.get("/S") == "/LBody":
                    return k_val
                if isinstance(k_obj, ArrayObject):
                    k_val = k_obj
            if isinstance(k_val, ArrayObject):
                for item in k_val:
                    if isinstance(item, IndirectObject):
                        item_obj = item.get_object()
                        if isinstance(item_obj, DictionaryObject) and item_obj.get("/S") == "/LBody":
                            return item
            lbody = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/StructElem"),
                    NameObject("/S"): NameObject("/LBody"),
                    NameObject("/P"): candidate_ref,
                    NameObject("/K"): ArrayObject(),
                }
            )
            lbody_ref = writer._add_object(lbody)
            _append_child_to_struct_k(cand_obj, lbody_ref)
            return lbody_ref
    return doc_struct_ref


def _find_document_struct_ref(struct_tree_root: DictionaryObject) -> IndirectObject | None:
    k_val = struct_tree_root.get("/K")
    if isinstance(k_val, IndirectObject):
        obj = k_val.get_object()
        if isinstance(obj, DictionaryObject) and obj.get("/S") == "/Document":
            return k_val
        if isinstance(obj, ArrayObject):
            k_val = obj
    if isinstance(k_val, ArrayObject):
        for item in k_val:
            if isinstance(item, IndirectObject):
                obj = item.get_object()
                if isinstance(obj, DictionaryObject) and obj.get("/S") == "/Document":
                    return item
        for item in k_val:
            if isinstance(item, IndirectObject):
                return item
    return None


def _append_child_to_struct_k(parent_struct: DictionaryObject, child_ref: IndirectObject) -> None:
    existing = parent_struct.get("/K")
    if existing is None:
        parent_struct[NameObject("/K")] = ArrayObject([child_ref])
    elif isinstance(existing, ArrayObject):
        existing.append(child_ref)
    elif isinstance(existing, IndirectObject):
        resolved = existing.get_object()
        if isinstance(resolved, ArrayObject):
            resolved.append(child_ref)
        else:
            parent_struct[NameObject("/K")] = ArrayObject([existing, child_ref])
    else:
        parent_struct[NameObject("/K")] = ArrayObject([existing, child_ref])


def _raw_page_content_bytes(page: DictionaryObject) -> bytes:
    contents = page.get("/Contents")
    if contents is None:
        return b""
    if isinstance(contents, IndirectObject):
        contents = contents.get_object()
    if isinstance(contents, ArrayObject):
        chunks: list[bytes] = []
        for item in contents:
            obj = item.get_object() if isinstance(item, IndirectObject) else item
            if hasattr(obj, "get_data"):
                chunks.append(obj.get_data())
        return b"\n".join(chunks)
    return contents.get_data() if hasattr(contents, "get_data") else b""


def stamp_toc_page_numbers(
    writer: PdfWriter,
    reader: PdfReader,
    outline: list[dict[str, Any]],
    *,
    reg_font_path: Path = TOC_FONT_REGULAR,
    bold_font_path: Path = TOC_FONT_BOLD,
    right_x: float = DEFAULT_TOC_RIGHT_X,
    min_leader_gap: float = 18.0,
    max_level: int | None = None,
) -> dict[str, int]:
    """Stamp PDF/UA-1 tagged right-aligned TOC page numbers & Layout Artifact dotted leaders."""
    flat_all = _flatten_outline_items(outline, max_level=max_level if max_level is not None else 3)
    if not flat_all:
        return {}

    destinations = reader.named_destinations
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }

    dest_page_by_id: dict[str, int] = {}
    stamped_page_numbers: dict[str, int] = {}
    for _, item_id, _ in flat_all:
        _dest_obj, dest_idx = heading_destination(
            reader,
            item_id,
            destinations=destinations,
            page_by_idnum=page_by_idnum,
        )
        dest_page_by_id[item_id] = dest_idx
        stamped_page_numbers[item_id] = dest_idx + 1

    toc_page_indices = _collect_toc_page_indices(writer.pages, flat_all, dest_page_by_id)
    target_ids_all = {item_id for _, item_id, _ in flat_all}
    grouped_links = _collect_grouped_toc_links(writer.pages, toc_page_indices, target_ids_all)

    # Support 2-level printed TOC (H1+H2) paired with 3-level PDF /Outlines bookmarks.
    flat_outline = flat_all
    if max_level is None:
        l3_ids = [item_id for lvl, item_id, _ in flat_all if lvl >= 3]
        if l3_ids and not any(item_id in grouped_links for item_id in l3_ids):
            flat_outline = [(lvl, item_id, title) for lvl, item_id, title in flat_all if lvl <= 2]
            stamped_page_numbers = {item_id: stamped_page_numbers[item_id] for _, item_id, _ in flat_outline}

    missing_links = [item_id for _, item_id, _ in flat_outline if item_id not in grouped_links]
    if missing_links:
        raise ValueError(f"TOC /Link annotations not found for heading IDs: {missing_links[:10]}")

    reg_ref, reg_widths = build_embedded_toc_font(writer, reg_font_path, "OMNITocSans")
    bold_ref, bold_widths = build_embedded_toc_font(writer, bold_font_path, "OMNITocSansBold")
    widths_by_alias = {
        DEFAULT_TOC_REG_FONT_ALIAS: reg_widths,
        DEFAULT_TOC_BOLD_FONT_ALIAS: bold_widths,
    }

    struct_tree_root = writer.root_object.get("/StructTreeRoot")
    if isinstance(struct_tree_root, IndirectObject):
        struct_tree_root = struct_tree_root.get_object()
    if not isinstance(struct_tree_root, DictionaryObject):
        struct_tree_root = None

    parent_tree: DictionaryObject | None = None
    doc_struct_ref: IndirectObject | None = None
    if struct_tree_root is not None:
        pt_obj = struct_tree_root.get("/ParentTree")
        if isinstance(pt_obj, IndirectObject):
            pt_obj = pt_obj.get_object()
        if isinstance(pt_obj, DictionaryObject):
            parent_tree = pt_obj
        doc_struct_ref = _find_document_struct_ref(struct_tree_root)

    overlay_ops_by_page: dict[int, list[str]] = {}

    for level, item_id, _ in flat_outline:
        entries = grouped_links[item_id]
        toc_p_idx, _min_x0, max_x1, y0, y1, _anchor_ref, anchor_annot = _pick_toc_last_visual_line(entries)

        page_no = stamped_page_numbers[item_id]
        page_str = str(page_no)
        font_alias, font_size = _TOC_STYLE_BY_LEVEL.get(level, (DEFAULT_TOC_REG_FONT_ALIAS, 9.0))
        num_w = _measure_toc_num_width(page_str, font_size, widths_by_alias[font_alias])
        num_x = right_x - num_w
        baseline_y = y0 + 0.18 * (y1 - y0)

        ops = overlay_ops_by_page.setdefault(toc_p_idx, [])
        if num_x - max_x1 >= min_leader_gap:
            x_start = 4.2 * math.ceil((max_x1 + 6.0) / 4.2)
            x_end = num_x - 6.0
            y_dot = baseline_y + 2.2
            if x_end > x_start:
                ops.append(
                    "/Artifact << /Type /Layout >> BDC\n"
                    f"q 0.55 0.52 0.48 RG 0.85 w 1 J [0 4.2] 0 d "
                    f"{x_start:.2f} {y_dot:.2f} m {x_end:.2f} {y_dot:.2f} l S Q\n"
                    "EMC"
                )

        page = writer.pages[toc_p_idx]
        mcid: int | None = None
        if struct_tree_root is not None and parent_tree is not None:
            parent_array = _ensure_page_parent_array(writer, page, struct_tree_root, parent_tree)
            annot_sp_key = anchor_annot.get("/StructParent")
            candidate = (
                _get_parent_tree_entry(parent_tree, int(annot_sp_key))
                if annot_sp_key is not None
                else None
            )
            parent_struct_ref = _resolve_toc_span_parent(
                writer,
                candidate if isinstance(candidate, IndirectObject) else None,
                doc_struct_ref,
            )
            if isinstance(parent_array, ArrayObject) and parent_struct_ref is not None:
                mcid = len(parent_array)
                span_ref = writer._add_object(
                    DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/StructElem"),
                            NameObject("/S"): NameObject("/Span"),
                            NameObject("/P"): parent_struct_ref,
                            NameObject("/Pg"): page.indirect_reference,
                            NameObject("/K"): NumberObject(mcid),
                        }
                    )
                )
                _append_child_to_struct_k(parent_struct_ref.get_object(), span_ref)
                parent_array.append(span_ref)
            if mcid is None:
                raise RuntimeError(
                    f"Tagged PDF failed to allocate /ParentTree MCID for TOC page number on page {toc_p_idx + 1}"
                )

        if mcid is not None:
            ops.append(
                f"/Span << /MCID {mcid} >> BDC\n"
                f"BT /{font_alias} {font_size:.2f} Tf 1 0 0 1 {num_x:.2f} {baseline_y:.2f} Tm ({page_str}) Tj ET\n"
                "EMC"
            )
        else:
            ops.append(
                f"BT /{font_alias} {font_size:.2f} Tf 1 0 0 1 {num_x:.2f} {baseline_y:.2f} Tm ({page_str}) Tj ET"
            )

        rect_obj = anchor_annot.get("/Rect")
        if rect_obj is not None and len(rect_obj) >= 4:
            rect_obj[2] = FloatObject(max(float(rect_obj[2]), right_x))

    for toc_p_idx, ops in overlay_ops_by_page.items():
        page = writer.pages[toc_p_idx]
        orig_bytes = _raw_page_content_bytes(page)
        overlay_bytes = ("\n".join(ops) + "\n").encode("latin-1")
        combined = b"q\n" + orig_bytes + b"\nQ\n" + overlay_bytes
        stream_decoded = DecodedStreamObject()
        stream_decoded.set_data(combined)
        page[NameObject("/Contents")] = writer._add_object(stream_decoded.flate_encode())

        resources = page.get("/Resources")
        if resources is None:
            resources = DictionaryObject()
            page[NameObject("/Resources")] = resources
        elif isinstance(resources, IndirectObject):
            resources = resources.get_object()
        fonts = resources.get("/Font")
        if fonts is None:
            fonts = DictionaryObject()
            resources[NameObject("/Font")] = fonts
        elif isinstance(fonts, IndirectObject):
            fonts = fonts.get_object()
        fonts[NameObject(f"/{DEFAULT_TOC_REG_FONT_ALIAS}")] = reg_ref
        fonts[NameObject(f"/{DEFAULT_TOC_BOLD_FONT_ALIAS}")] = bold_ref

    return stamped_page_numbers


def _pdf_escape_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _running_header_chapter_label(item_id: str, *, volume: str = DEFAULT_PDF_VOLUME) -> str:
    """Return a clean pure-ASCII running-header indicator safe for OMNITocSans (zero CJK/Kangxi risk)."""
    raw = item_id.strip().lstrip("/")
    vol = normalize_pdf_volume(volume)
    roman = _resolve_volume_theme(vol).get("roman", "")
    vol_prefix = f"Vol. {roman} - " if roman else ""

    if raw.startswith("hb-"):
        key = raw.removeprefix("hb-")
        m_hb = re.fullmatch(r"hb(\d+)", key, re.I)
        if m_hb:
            return f"{vol_prefix}HB-{int(m_hb.group(1)):02d}"
        return f"{vol_prefix}Handbook"
    if raw.startswith("ex-"):
        key = raw.removeprefix("ex-")
        m_ex_ch = re.fullmatch(r"ex_ch(\d+[a-z]?)", key, re.I)
        if m_ex_ch:
            num = m_ex_ch.group(1)
            return f"{vol_prefix}Ex. {num.zfill(2) if num.isdigit() else num}"
        m_ex_app = re.fullmatch(r"ex_appendix_([a-z])", key, re.I)
        if m_ex_app:
            return f"{vol_prefix}Ex. App. {m_ex_app.group(1).upper()}"
        return f"{vol_prefix}Workbook"

    key = raw.removeprefix("ch-")
    if key == "overview":
        return f"{vol_prefix}Overview"
    if key == "quickstart":
        return f"{vol_prefix}Quickstart"
    m_ch = re.fullmatch(r"ch(\d+[a-z]?)", key, re.I)
    if m_ch:
        num = m_ch.group(1)
        return f"{vol_prefix}Ch. {num.zfill(2) if num.isdigit() else num}"
    m_app = re.fullmatch(r"appendix_([a-z])", key, re.I)
    if m_app:
        return f"{vol_prefix}App. {m_app.group(1).upper()}"
    cleaned = re.sub(r"[^A-Za-z0-9 .:/&\-]+", " ", key.replace("_", " ").replace("-", " ")).strip()
    return f"{vol_prefix}{cleaned.title()}" if cleaned else f"{vol_prefix}Monograph"


def _find_or_embed_pagination_font(
    writer: PdfWriter,
    reg_font_path: Path = TOC_FONT_REGULAR,
) -> tuple[IndirectObject, dict[int, int]]:
    """Reuse the already-embedded OMNITocSans font reference if present with full ASCII range, else embed once."""
    for page in writer.pages:
        resources = page.get("/Resources")
        if isinstance(resources, IndirectObject):
            resources = resources.get_object()
        if not isinstance(resources, DictionaryObject):
            continue
        fonts = resources.get("/Font")
        if isinstance(fonts, IndirectObject):
            fonts = fonts.get_object()
        if not isinstance(fonts, DictionaryObject):
            continue
        font_ref = fonts.get(f"/{DEFAULT_TOC_REG_FONT_ALIAS}")
        if isinstance(font_ref, IndirectObject):
            font_obj = font_ref.get_object()
            if isinstance(font_obj, DictionaryObject):
                first_c = int(font_obj.get("/FirstChar", 32))
                last_c = int(font_obj.get("/LastChar", 57))
                widths_arr = font_obj.get("/Widths")
                if isinstance(widths_arr, IndirectObject):
                    widths_arr = widths_arr.get_object()
                if first_c <= 32 and last_c >= 122 and isinstance(widths_arr, ArrayObject):
                    widths_by_cp = {first_c + i: int(w) for i, w in enumerate(widths_arr)}
                    return font_ref, widths_by_cp
    return build_embedded_toc_font(
        writer,
        reg_font_path,
        "OMNITocSans",
        first_char=DEFAULT_TOC_FIRST_CHAR,
        last_char=DEFAULT_TOC_LAST_CHAR,
    )


def stamp_running_headers_and_footers(
    writer: PdfWriter,
    reader: PdfReader,
    outline: list[dict[str, Any]],
    *,
    reg_font_path: Path = TOC_FONT_REGULAR,
    english: bool = False,
    volume: str = DEFAULT_PDF_VOLUME,
    has_series_map: bool = False,
    has_top18_card: bool = False,
) -> dict[str, int]:
    """Stamp PDF/UA-1 Pagination Artifacts (running header + centered page number footer) on pages 2..N.

    Reuses the embedded ``OMNITocSans`` (pure-ASCII 32..126, zero CJK/Kangxi-radical risk, zero extra font bytes).
    Uses crisp ``Vol. 0 - 00b`` / ``Vol. I - Ch. 04`` / ``Vol. VIII - HB-01`` / ``Vol. VII - Ex. 04`` labels aligned to the 18mm margin.
    Skips cover page 1, omits top header on chapter-opening pages so H1 banners remain uncluttered,
    and wraps every draw operation in ``/Artifact << /Type /Pagination >> BDC ... EMC``.
    """
    total_pages = len(writer.pages)
    if total_pages <= 1:
        return {"pages_stamped": 0, "headers_stamped": 0, "footers_stamped": 0}

    vol = normalize_pdf_volume(volume)
    roman = _resolve_volume_theme(vol).get("roman", "")

    destinations = reader.named_destinations
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }

    chapter_starts: list[tuple[int, str]] = []
    for item in outline:
        item_id = str(item.get("id", "")).lstrip("/")
        if not item_id:
            continue
        try:
            _dest, dest_idx = heading_destination(
                reader,
                item_id,
                destinations=destinations,
                page_by_idnum=page_by_idnum,
            )
        except Exception:
            continue
        if 0 <= dest_idx < total_pages:
            chapter_starts.append((dest_idx, _running_header_chapter_label(item_id, volume=vol)))
    chapter_starts.sort(key=lambda pair: pair[0])

    first_chap_page = chapter_starts[0][0] if chapter_starts else 1
    chapter_start_set = {p_idx for p_idx, _ in chapter_starts}

    font_ref, widths_by_cp = _find_or_embed_pagination_font(writer, reg_font_path)
    book_short_title = (
        f"Omni & Speech LM Tutorial - Vol. {roman}"
        if roman
        else "Omni & Speech LM Tutorial"
    )
    header_size = 8.0
    footer_size = 8.5
    margin_x = 51.02  # 18mm A4 side margin

    def _chapter_label_for_page(p_idx: int) -> str:
        if has_series_map and p_idx == 1 and p_idx < first_chap_page:
            return f"Vol. {roman} - Series Map" if roman else "Series Map"
        if p_idx < first_chap_page:
            return f"Vol. {roman} - Contents" if roman else "Contents"
        if has_top18_card and p_idx == total_pages - 1:
            return f"Vol. {roman} - Top 18 Terms" if roman else "Top 18 Terms"
        label = f"Vol. {roman}" if roman else "Monograph"
        for start_idx, ch_lbl in chapter_starts:
            if start_idx <= p_idx:
                label = ch_lbl
            else:
                break
        return label

    pages_stamped = 0
    headers_stamped = 0
    footers_stamped = 0

    for p_idx in range(1, total_pages):
        page = writer.pages[p_idx]
        page_w = float(page.mediabox.width)
        page_h = float(page.mediabox.height)
        page_no = p_idx + 1
        footer_text = f"{page_no} / {total_pages}"
        footer_w = _measure_toc_num_width(footer_text, footer_size, widths_by_cp)
        footer_x = max(margin_x, (page_w - footer_w) / 2.0)
        footer_y = 28.0

        draw_ops: list[str] = [
            "/Artifact << /Type /Pagination >> BDC",
            "q",
        ]

        # Omit top running header on chapter opening pages so the H1 banner stays crisp.
        if p_idx not in chapter_start_set:
            header_y = page_h - 32.0
            rule_y = page_h - 38.0
            right_label = _chapter_label_for_page(p_idx)
            right_w = _measure_toc_num_width(right_label, header_size, widths_by_cp)
            right_x = max(margin_x + 120.0, page_w - margin_x - right_w)
            draw_ops.append(
                f"0.82 0.80 0.77 RG 0.45 w {margin_x:.2f} {rule_y:.2f} m {page_w - margin_x:.2f} {rule_y:.2f} l S"
            )
            draw_ops.append(
                "0.42 0.40 0.37 rg "
                f"BT /{DEFAULT_TOC_REG_FONT_ALIAS} {header_size:.2f} Tf "
                f"1 0 0 1 {margin_x:.2f} {header_y:.2f} Tm ({_pdf_escape_literal(book_short_title)}) Tj ET"
            )
            draw_ops.append(
                "0.42 0.40 0.37 rg "
                f"BT /{DEFAULT_TOC_REG_FONT_ALIAS} {header_size:.2f} Tf "
                f"1 0 0 1 {right_x:.2f} {header_y:.2f} Tm ({_pdf_escape_literal(right_label)}) Tj ET"
            )
            headers_stamped += 1

        draw_ops.append(
            "0.36 0.35 0.33 rg "
            f"BT /{DEFAULT_TOC_REG_FONT_ALIAS} {footer_size:.2f} Tf "
            f"1 0 0 1 {footer_x:.2f} {footer_y:.2f} Tm ({_pdf_escape_literal(footer_text)}) Tj ET"
        )
        draw_ops.extend(["Q", "EMC"])
        footers_stamped += 1
        pages_stamped += 1

        orig_bytes = _raw_page_content_bytes(page)
        overlay_bytes = ("\n".join(draw_ops) + "\n").encode("latin-1")
        combined = b"q\n" + orig_bytes + b"\nQ\n" + overlay_bytes
        stream_decoded = DecodedStreamObject()
        stream_decoded.set_data(combined)
        page[NameObject("/Contents")] = writer._add_object(stream_decoded.flate_encode())

        resources = page.get("/Resources")
        if resources is None:
            resources = DictionaryObject()
            page[NameObject("/Resources")] = resources
        elif isinstance(resources, IndirectObject):
            resources = resources.get_object()
        fonts = resources.get("/Font")
        if fonts is None:
            fonts = DictionaryObject()
            resources[NameObject("/Font")] = fonts
        elif isinstance(fonts, IndirectObject):
            fonts = fonts.get_object()
        fonts[NameObject(f"/{DEFAULT_TOC_REG_FONT_ALIAS}")] = font_ref

    return {
        "pages_stamped": pages_stamped,
        "headers_stamped": headers_stamped,
        "footers_stamped": footers_stamped,
    }


def _extract_right_column_numbers(
    page: Any,
    *,
    right_x_min: float = 490.0,
    line_y_tol: float = 2.0,
) -> list[tuple[float, float, str]]:
    fragments: list[tuple[float, float, str]] = []

    def _visitor(text: str, cm: list[float], tm: list[float], _font_dict: Any, _font_size: float) -> None:
        if not text:
            return
        stripped = text.strip()
        if not stripped:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        if x >= right_x_min and stripped.isdigit():
            fragments.append((float(x), float(y), stripped))

    page.extract_text(visitor_text=_visitor)
    if not fragments:
        return []

    fragments.sort(key=lambda t: (-t[1], t[0]))
    groups: list[list[tuple[float, float, str]]] = []
    for frag in fragments:
        if groups and abs(frag[1] - groups[-1][0][1]) <= line_y_tol:
            groups[-1].append(frag)
        else:
            groups.append([frag])

    tokens: list[tuple[float, float, str]] = []
    for grp in groups:
        grp.sort(key=lambda t: t[0])
        tokens.append((grp[0][0], sum(t[1] for t in grp) / len(grp), "".join(t[2] for t in grp)))
    return tokens


def _infer_outline_from_toc_links(reader: PdfReader) -> list[dict[str, Any]]:
    """Fallback outline inference from TOC /Link annotations when outline is not explicitly supplied."""
    destinations = reader.named_destinations
    known_dests = {str(k).lstrip("/") for k in destinations}
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }
    seen: set[str] = set()
    inferred: list[dict[str, Any]] = []
    first_dest_page: int | None = None
    for p_idx in range(1, len(reader.pages)):
        if first_dest_page is not None and p_idx >= first_dest_page:
            break
        annots = reader.pages[p_idx].get("/Annots") or []
        if isinstance(annots, IndirectObject):
            annots = annots.get_object()
        for annot_ref in annots:
            annot = annot_ref.get_object() if isinstance(annot_ref, IndirectObject) else annot_ref
            if not isinstance(annot, DictionaryObject):
                continue
            dest_name = _extract_link_dest_name(annot)
            if not dest_name or dest_name not in known_dests or dest_name in seen:
                continue
            _d, dest_p = heading_destination(
                reader, dest_name, destinations=destinations, page_by_idnum=page_by_idnum
            )
            if dest_p <= p_idx:
                continue
            if first_dest_page is None:
                first_dest_page = dest_p
            seen.add(dest_name)
            inferred.append({"id": dest_name, "title": dest_name, "level": 1})
    return inferred


def validate_pdf_toc_page_numbers(
    reader_or_path: PdfReader | Path | str,
    outline: list[dict[str, Any]] | None = None,
    *,
    right_x_min: float = 485.0,
    y_tol: float = 4.5,
    max_level: int | None = None,
) -> dict[str, int]:
    """Verify 1-to-1 equality between stamped right-column TOC page numbers and actual destinations."""
    reader = reader_or_path if isinstance(reader_or_path, PdfReader) else PdfReader(str(reader_or_path))
    effective_outline = outline if outline is not None else _infer_outline_from_toc_links(reader)
    flat_all = _flatten_outline_items(effective_outline, max_level=max_level if max_level is not None else 3)
    if not flat_all:
        raise AssertionError("PDF TOC validation found 0 outline entries")

    destinations = reader.named_destinations
    page_by_idnum = {
        page.indirect_reference.idnum: idx
        for idx, page in enumerate(reader.pages)
        if getattr(page, "indirect_reference", None) is not None
    }

    dest_page_by_id: dict[str, int] = {}
    expected_by_id: dict[str, int] = {}
    for _, item_id, _ in flat_all:
        _d, dest_idx = heading_destination(
            reader,
            item_id,
            destinations=destinations,
            page_by_idnum=page_by_idnum,
        )
        dest_page_by_id[item_id] = dest_idx
        expected_by_id[item_id] = dest_idx + 1

    toc_page_indices = _collect_toc_page_indices(reader.pages, flat_all, dest_page_by_id)
    target_ids_all = {item_id for _, item_id, _ in flat_all}
    grouped_links = _collect_grouped_toc_links(reader.pages, toc_page_indices, target_ids_all)

    flat_outline = flat_all
    if max_level is None:
        l3_ids = [item_id for lvl, item_id, _ in flat_all if lvl >= 3]
        if l3_ids and not any(item_id in grouped_links for item_id in l3_ids):
            flat_outline = [(lvl, item_id, title) for lvl, item_id, title in flat_all if lvl <= 2]

    tokens_by_page = {
        p_idx: _extract_right_column_numbers(reader.pages[p_idx], right_x_min=right_x_min)
        for p_idx in toc_page_indices
    }
    toc_pages_with_links = sorted(
        {p_idx for links in grouped_links.values() for p_idx, *_ in links}
    )
    first_toc_page = toc_pages_with_links[0] if toc_pages_with_links else (1 if 1 in toc_page_indices else None)
    if first_toc_page is not None and len(tokens_by_page.get(first_toc_page, [])) == 0:
        raise AssertionError(
            f"Page {first_toc_page + 1} (index {first_toc_page}) has 0 stamped right-column TOC page numbers"
        )

    matched_tokens: dict[int, set[int]] = {p_idx: set() for p_idx in toc_page_indices}
    verified: dict[str, int] = {}

    for _, item_id, title in flat_outline:
        if item_id not in grouped_links:
            raise AssertionError(f"Missing TOC /Link annotation for {item_id!r} ({title!r})")
        toc_p_idx, _min_x0, _max_x1, y0, y1, _aref, _aobj = _pick_toc_last_visual_line(grouped_links[item_id])
        baseline_y = y0 + 0.18 * (y1 - y0)

        page_tokens = tokens_by_page.get(toc_p_idx, [])
        candidates = [
            (abs(tok_y - baseline_y), idx, tok_text)
            for idx, (_tok_x, tok_y, tok_text) in enumerate(page_tokens)
            if abs(tok_y - baseline_y) <= y_tol and idx not in matched_tokens[toc_p_idx]
        ]
        if not candidates:
            raise AssertionError(
                f"No right-column page number found for {item_id!r} ({title!r}) "
                f"on page {toc_p_idx + 1} near y={baseline_y:.2f} (tol={y_tol})"
            )
        candidates.sort(key=lambda t: t[0])
        _dist, tok_idx, tok_text = candidates[0]
        matched_tokens[toc_p_idx].add(tok_idx)

        actual = int(tok_text)
        expected = expected_by_id[item_id]
        if actual != expected:
            raise AssertionError(
                f"TOC page number mismatch for {item_id!r} ({title!r}) "
                f"on page {toc_p_idx + 1}: stamped={actual}, expected={expected}"
            )
        verified[item_id] = actual

    return verified


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def _estimate_span_width(text: str, font_size: float) -> float:
    fs = font_size if font_size and font_size > 0 else 10.0
    return sum(fs * (0.95 if _is_cjk_char(ch) else 0.55) for ch in text)


_BLOCK_STRUCT_ROLES = frozenset(
    {"/TD", "/TH", "/LI", "/P", "/H1", "/H2", "/H3", "/H4", "/H5", "/H6", "/Caption"}
)
_RANGE_CONNECTOR_CHARS = frozenset("-–—~～+、/")

_ZH_ORPHAN_REF_PAIRS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"(第\s*\d+(?:\s*[–—\-~～、/]\s*\d+){0,2})$"),
        re.compile(r"^(章|节|层|阶段|篇|条|步|讲|课|卷|部分|轮|帧)"),
    ),
    (
        re.compile(r"(第\s*\d+(?:\s*[–—\-~～、/]\s*\d+)?\s*[–—\-~～、/])$"),
        re.compile(r"^(\d+(?:\s*[–—\-~～、/]\s*\d+)?\s*(?:章|节|层|阶段|篇|条|步|讲|课|卷|部分|轮|帧))"),
    ),
    (
        re.compile(r"(第)$"),
        re.compile(r"^(\d+(?:\s*[–—\-~～、/]\s*\d+){0,2}\s*(?:章|节|层|阶段|篇|条|步|讲|课|卷|部分|轮|帧))"),
    ),
    (
        re.compile(r"(阶段)$"),
        re.compile(r"^(\d+[A-Za-z]?(?:\s*[–—\-~～]\s*\d+[A-Za-z]?)?)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(阶段\s*\d+[A-Za-z]?\s*[–—\-~～])$"),
        re.compile(r"^(\d+[A-Za-z]?)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(附录)$"),
        re.compile(r"^([A-C]\d*(?:\s*[–—\-~～]\s*[A-C]\d*)?)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(附录\s*[A-C]\d*\s*[–—\-~～])$"),
        re.compile(r"^([A-C]\d*)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(关卡)$"),
        re.compile(r"^([1-5][A-Za-z]?(?:\s*[+–—\-~～]\s*[1-5][A-Za-z]?)*)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(关卡\s*[1-5][A-Za-z]?\s*[+–—\-~～])$"),
        re.compile(r"^([1-5][A-Za-z]?)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(图|表)$"),
        re.compile(
            r"^(?!(?:19|20)\d{2}\s*[年～~–—\-])"
            r"(\d+(?:\([a-z0-9]+\)|[A-Za-z])?(?:[\-–—~～]\d+(?:\([a-z0-9]+\)|[A-Za-z])?)?)"
            r"(?![A-Za-z0-9_.])(?!\s*(?:张|幅|份|套|分钟|小时))"
        ),
    ),
    (
        re.compile(r"((?:图|表)\s*\d+(?:\([a-z0-9]+\)|[A-Za-z])?\s*[\-–—~～])$"),
        re.compile(r"^(\d+(?:\([a-z0-9]+\)|[A-Za-z])?)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(公)$"),
        re.compile(r"^(式\s*(?:\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)|\d+[a-z]?[-–—]\d+[a-z]?))(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"(公式|(?<!公)式)$"),
        re.compile(r"^(\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)|\d+[a-z]?[-–—]\d+[a-z]?)(?![A-Za-z0-9_.])"),
    ),
    (
        re.compile(r"((?:(?:公式|式)\s*)?\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)\s*[\-–—~～])$"),
        re.compile(r"^(\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\))"),
    ),
    (re.compile(r"([cC][hH]\d{1,2}\s*清)$"), re.compile(r"^(单)")),
    (re.compile(r"(?<![A-Za-z0-9_])([cC][hH]\d{1,2})$"), re.compile(r"^(清单)")),
]

_EN_ORPHAN_REF_PAIRS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Chs?\.?|Chapter|(?<!\d\s)Chapters)$"),
        re.compile(r"^(\d+(?:[\-–—~～]\d+)?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])((?:Chs?\.?|Chapters?)\s+\d+\s*[\-–—~～])$"),
        re.compile(r"^(\d+)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Secs?\.?|Section|(?<!\d\s)Sections)$"),
        re.compile(r"^(\d+(?:\.\d+)*(?:[\-–—~～]\d+(?:\.\d+)*)?)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])((?:Secs?\.?|Sections?)\s+\d+(?:\.\d+)*\s*[\-–—~～])$"),
        re.compile(r"^(\d+(?:\.\d+)*)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Figs?\.?|Figure|Table|(?<!\d\s)(?:Figures|Tables))$"),
        re.compile(r"^(\d+(?:\([a-z0-9]+\)|[A-Za-z])?(?:[\-–—~～]\d+(?:\([a-z0-9]+\)|[A-Za-z])?)?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])((?:Figs?\.?|Figures?|Tables?)\s+\d+[A-Za-z]?\s*[\-–—~～])$"),
        re.compile(r"^(\d+[A-Za-z]?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Eqs?\.?|Equation|(?<!\d\s)Equations)$"),
        re.compile(r"^(\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)|\d+(?:[\-–—~～]\d+)*[a-z]?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])((?:(?:Eqs?\.?|Equations?)\s+)?\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\)\s*[\-–—~～])$"),
        re.compile(r"^(\(\d+(?:[a-z]?[-–—]\d+[a-z]?)?\))"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Apps?\.?|Appendix|(?<!\d\s)Appendices)$"),
        re.compile(r"^([A-C](?:[\-–—~～][A-C])?)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])((?:Apps?\.?|Appendi(?:x|ces))\s+[A-C]\s*[\-–—~～])$"),
        re.compile(r"^([A-C])(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Track|(?<!\d\s)Tracks)$"),
        re.compile(r"^([A-D](?:[\-–—~～][A-D])?)(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Tracks?\s+[A-D]\s*[\-–—~～])$"),
        re.compile(r"^([A-D])(?![A-Za-z0-9_])"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Stage|(?<!\d\s)Stages)$"),
        re.compile(r"^([0-6][A-Za-z]?(?:[\-–—~～][0-6][A-Za-z]?)?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Stages?\s+[0-6][A-Za-z]?\s*[\-–—~～])$"),
        re.compile(r"^([0-6][A-Za-z]?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Part|(?<!\d\s)Parts)$"),
        re.compile(r"^((?:[IVX]{1,4}|[1-5])(?:[\-–—~～](?:[IVX]{1,4}|[1-5]))?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Gate|(?<!\d\s)Gates)$"),
        re.compile(r"^([1-5][A-Za-z]?(?:\s*[+–—\-~～]\s*[1-5][A-Za-z]?)*)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Gates?\s+[1-5][A-Za-z]?\s*[+–—\-~～])$"),
        re.compile(r"^([1-5][A-Za-z]?)(?![A-Za-z0-9_])(?!\.\d)"),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_\-])(Lab|(?<!\d\s)Labs)$"),
        re.compile(r"^([1-6](?:[\-–—~～][1-6])?)(?![A-Za-z0-9_.])"),
    ),
    (re.compile(r"(?<![A-Za-z0-9_\-])([cC][hH]\d{1,2})$"), re.compile(r"^(Manifest)(?![A-Za-z0-9_])")),
]


_PositionedFragment = tuple[float, float, float, str, frozenset[str], frozenset[str]]
_PositionedSegment = tuple[float, float, float, str, frozenset[str], frozenset[str]]


class _PdfStructBlockResolver:
    """Resolve per-page MCIDs to enclosing PDF/UA-1 block elements (/TD, /TH, /LI, /P, /H1..H6)."""

    def __init__(self, reader: PdfReader | None) -> None:
        self._parent_tree: DictionaryObject | None = None
        self._block_cache: dict[int, tuple[str, int]] = {}
        if reader is None:
            return
        try:
            root = reader.trailer.get("/Root")
            if isinstance(root, IndirectObject):
                root = root.get_object()
            if not isinstance(root, DictionaryObject):
                return
            st = root.get("/StructTreeRoot")
            if isinstance(st, IndirectObject):
                st = st.get_object()
            if not isinstance(st, DictionaryObject):
                return
            pt = st.get("/ParentTree")
            if isinstance(pt, IndirectObject):
                pt = pt.get_object()
            if isinstance(pt, DictionaryObject):
                self._parent_tree = pt
        except Exception:
            self._parent_tree = None

    def _resolve_elem_block(self, elem_ref_or_obj: Any) -> tuple[str, int] | None:
        cur = elem_ref_or_obj
        obj_key: int | None = None
        if isinstance(cur, IndirectObject):
            obj_key = int(cur.idnum)
            cached = self._block_cache.get(obj_key)
            if cached is not None:
                return cached
            cur = cur.get_object()
        if not isinstance(cur, DictionaryObject):
            return None
        if obj_key is None:
            obj_key = id(cur)
            cached = self._block_cache.get(obj_key)
            if cached is not None:
                return cached

        visited: list[int] = [obj_key]
        seen: set[int] = {obj_key}
        node: DictionaryObject = cur
        node_key: int = obj_key
        result: tuple[str, int] | None = None
        while True:
            role = str(node.get("/S", ""))
            if role in _BLOCK_STRUCT_ROLES:
                result = ("struct", node_key)
                break
            parent = node.get("/P")
            if parent is None:
                result = ("root", node_key)
                break
            if isinstance(parent, IndirectObject):
                next_key = int(parent.idnum)
                if next_key in self._block_cache:
                    result = self._block_cache[next_key]
                    break
                if next_key in seen:
                    result = ("root", node_key)
                    break
                parent_obj = parent.get_object()
            else:
                parent_obj = parent
                next_key = id(parent_obj)
                if next_key in seen:
                    result = ("root", node_key)
                    break
            if not isinstance(parent_obj, DictionaryObject) or parent_obj.get("/Type") == "/StructTreeRoot":
                result = ("root", node_key)
                break
            seen.add(next_key)
            visited.append(next_key)
            node = parent_obj
            node_key = next_key

        for k in visited:
            self._block_cache[k] = result
        return result

    def page_mcid_blocks(self, page: Any) -> dict[int, tuple[str, int]]:
        if self._parent_tree is None:
            return {}
        sp = page.get("/StructParents")
        if isinstance(sp, IndirectObject):
            sp = sp.get_object()
        if sp is None:
            return {}
        try:
            sp_idx = int(sp)
        except (TypeError, ValueError):
            return {}
        entry = _get_parent_tree_entry(self._parent_tree, sp_idx)
        if isinstance(entry, IndirectObject):
            entry = entry.get_object()
        if not isinstance(entry, (ArrayObject, list)):
            return {}
        mapping: dict[int, tuple[str, int]] = {}
        for mcid, item in enumerate(entry):
            if item is None:
                continue
            blk = self._resolve_elem_block(item)
            if blk is not None:
                mapping[mcid] = blk
        return mapping


def _extract_page_link_boxes(page: Any) -> list[tuple[float, float, float, float, str]]:
    boxes: list[tuple[float, float, float, float, str]] = []
    annots = page.get("/Annots")
    if not annots:
        return boxes
    if isinstance(annots, IndirectObject):
        annots = annots.get_object()
    if not isinstance(annots, (ArrayObject, list)):
        return boxes
    for annot_ref in annots:
        annot = annot_ref.get_object() if isinstance(annot_ref, IndirectObject) else annot_ref
        if not isinstance(annot, DictionaryObject) or annot.get("/Subtype") != "/Link":
            continue
        rect = annot.get("/Rect")
        if not rect or len(rect) < 4:
            continue
        target = _extract_link_dest_name(annot)
        if target:
            target_key = f"dest:{target}"
        else:
            action = annot.get("/A")
            if isinstance(action, IndirectObject):
                action = action.get_object()
            uri = action.get("/URI") if isinstance(action, DictionaryObject) else None
            if not uri:
                continue
            target_key = f"uri:{uri}"
        x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), target_key))
    return boxes


def _match_fragment_links(
    x0: float,
    x1: float,
    y: float,
    link_boxes: list[tuple[float, float, float, float, str]],
) -> frozenset[str]:
    if not link_boxes:
        return frozenset()
    hits: set[str] = set()
    min_overlap = min(2.0, max(0.5, 0.25 * (x1 - x0)))
    for bx0, by0, bx1, by1, target_key in link_boxes:
        if (by0 - 2.5) <= y <= (by1 + 3.5):
            overlap = min(x1, bx1) - max(x0, bx0)
            if overlap >= min_overlap or (bx0 - 1.5 <= x0 <= bx1 + 1.5):
                hits.add(target_key)
    return frozenset(hits)


def _group_fragments_into_segments(
    fragments: list[tuple[float, float, float, str]] | list[_PositionedFragment],
) -> list[_PositionedSegment]:
    if not fragments:
        return []
    norm: list[_PositionedFragment] = []
    for frag in fragments:
        if len(frag) >= 6:
            norm.append((frag[0], frag[1], frag[2], frag[3], frag[4], frag[5]))  # type: ignore[index]
        else:
            norm.append((frag[0], frag[1], frag[2], frag[3], frozenset(), frozenset()))  # type: ignore[index]
    norm.sort(key=lambda f: (-f[0], f[1]))
    lines: list[list[_PositionedFragment]] = []
    for frag in norm:
        if not lines or abs(frag[0] - lines[-1][0][0]) > 1.8:
            lines.append([frag])
        else:
            lines[-1].append(frag)

    segments: list[_PositionedSegment] = []
    for line in lines:
        line.sort(key=lambda f: f[1])
        cur_y, cur_x0, cur_x1 = line[0][0], line[0][1], line[0][2]
        cur_parts = [line[0][3]]
        first_links = line[0][4]
        last_links = line[0][5]
        for y, x0, x1, txt, flinks, llinks in line[1:]:
            gap = x0 - cur_x1
            if gap > 25.0:
                segments.append((cur_y, cur_x0, cur_x1, "".join(cur_parts), first_links, last_links))
                cur_y, cur_x0, cur_x1 = y, x0, x1
                cur_parts = [txt]
                first_links = flinks
                last_links = llinks
            else:
                if gap > 1.5 and not (_is_cjk_char(cur_parts[-1][-1]) and _is_cjk_char(txt[0])):
                    cur_parts.append(" " + txt)
                else:
                    cur_parts.append(txt)
                cur_x1 = max(cur_x1, x1)
                last_links = llinks
        segments.append((cur_y, cur_x0, cur_x1, "".join(cur_parts), first_links, last_links))

    segments.sort(key=lambda s: (-s[0], s[1]))
    return segments


def _extract_page_block_segments(
    page: Any,
    resolver: _PdfStructBlockResolver | None = None,
) -> list[tuple[bool, list[_PositionedSegment]]]:
    if resolver is None:
        pdf_owner = getattr(page, "pdf", None)
        resolver = _PdfStructBlockResolver(pdf_owner if isinstance(pdf_owner, PdfReader) else None)
    mcid_blocks = resolver.page_mcid_blocks(page)
    link_boxes = _extract_page_link_boxes(page)

    bdc_stack: list[tuple[str, tuple[str, int] | None]] = []
    partitioned: dict[tuple[str, int], list[_PositionedFragment]] = {}
    untagged_frags: list[_PositionedFragment] = []
    saw_mcid = bool(mcid_blocks)

    def visitor_op(op: bytes, args: list[Any], _cm: Any, _tm: Any) -> None:
        nonlocal saw_mcid
        if op == b"BDC":
            tag = str(args[0]) if args else ""
            props = args[1] if len(args) >= 2 else None
            if isinstance(props, IndirectObject):
                props = props.get_object()
            if tag == "/Artifact":
                bdc_stack.append(("artifact", None))
            elif isinstance(props, (DictionaryObject, dict)) and "/MCID" in props:
                saw_mcid = True
                try:
                    mcid = int(props["/MCID"])
                except (TypeError, ValueError):
                    mcid = -1
                blk = mcid_blocks.get(mcid, ("mcid", mcid))
                bdc_stack.append(("mcid", blk))
            else:
                bdc_stack.append(("other", None))
        elif op == b"BMC":
            tag = str(args[0]) if args else ""
            if tag == "/Artifact":
                bdc_stack.append(("artifact", None))
            else:
                bdc_stack.append(("other", None))
        elif op == b"EMC":
            if bdc_stack:
                bdc_stack.pop()

    def visitor_txt(text: str, cm: Any, tm: Any, _font_dict: Any, font_size: Any) -> None:
        if not text:
            return
        for kind, _blk in reversed(bdc_stack):
            if kind == "artifact":
                return
        stripped = text.strip()
        if not stripped:
            return
        tx, ty = float(tm[4]), float(tm[5])
        x = tx * float(cm[0]) + ty * float(cm[2]) + float(cm[4])
        y = tx * float(cm[1]) + ty * float(cm[3]) + float(cm[5])
        fs = float(font_size or 10.0)
        scale_y = abs(float(tm[3]) * float(cm[3])) or abs(float(tm[3])) or 1.0
        eff_fs = fs * scale_y if fs <= 2.0 else fs
        w = _estimate_span_width(stripped, eff_fs)
        links = _match_fragment_links(x, x + w, y, link_boxes)
        frag: _PositionedFragment = (y, x, x + w, stripped, links, links)
        untagged_frags.append(frag)
        active_blk: tuple[str, int] | None = None
        for kind, blk in reversed(bdc_stack):
            if kind == "mcid" and blk is not None:
                active_blk = blk
                break
        key = active_blk if active_blk is not None else ("unmarked", 0)
        partitioned.setdefault(key, []).append(frag)

    page.extract_text(visitor_operand_before=visitor_op, visitor_text=visitor_txt)
    if not saw_mcid:
        return [(False, _group_fragments_into_segments(untagged_frags))]
    return [
        (blk_key[0] == "struct", _group_fragments_into_segments(frags))
        for blk_key, frags in partitioned.items()
        if frags
    ]


def _is_zh_compound_noun_ending(line_prefix: str, matched_tok: str) -> bool:
    if matched_tok.startswith("表") and _ZH_COMPOUND_BIAO_PREFIX_RE.search(line_prefix):
        return True
    if matched_tok.startswith("图") and _ZH_COMPOUND_TU_PREFIX_RE.search(line_prefix):
        return True
    return False


def _scan_segments_for_orphan_wraps(
    segments: list[_PositionedSegment] | list[tuple[float, float, float, str]],
    pairs: list[tuple[re.Pattern[str], re.Pattern[str]]],
    page_num: int,
    *,
    single_box_block: bool = False,
) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    norm: list[_PositionedSegment] = [
        (s[0], s[1], s[2], s[3], s[4], s[5])  # type: ignore[index]
        if len(s) >= 6
        else (s[0], s[1], s[2], s[3], frozenset(), frozenset())  # type: ignore[index]
        for s in segments
    ]
    n = len(norm)
    for i in range(n):
        y1, x1_start, x1_end, text1, _first_links1, last_links1 = norm[i]
        if single_box_block and any(
            abs(norm[k][0] - y1) <= 2.2 and norm[k][1] > x1_end + 4.0 for k in range(n) if k != i
        ):
            continue
        rstripped1 = text1.rstrip()
        matched_prefix: tuple[str, re.Pattern[str]] | None = None
        for end_re, start_re in pairs:
            m1 = end_re.search(rstripped1)
            if not m1:
                continue
            cand_tok = m1.group(1)
            if _is_zh_compound_noun_ending(rstripped1[: m1.start(1)], cand_tok):
                continue
            matched_prefix = (cand_tok, start_re)
            break
        if matched_prefix is None:
            continue
        prefix_tok, start_re = matched_prefix
        is_range_connector_end = bool(prefix_tok) and (prefix_tok[-1] in _RANGE_CONNECTOR_CHARS)
        best_next: tuple[float, float, str, frozenset[str]] | None = None
        for j in range(i + 1, n):
            y2, x2_start, _x2_end, text2, first_links2, _last_links2 = norm[j]
            dy = y1 - y2
            if dy < 5.0:
                continue
            if dy > 28.0:
                break
            dx = abs(x2_start - x1_start)
            if dx > 85.0:
                continue
            key = (round(dy, 1), dx)
            if best_next is None or key < (best_next[0], best_next[1]):
                best_next = (key[0], key[1], text2.lstrip(), first_links2)
        if best_next is None:
            continue
        next_text, next_first_links = best_next[2], best_next[3]
        if (
            not is_range_connector_end
            and last_links1
            and next_first_links
            and last_links1.isdisjoint(next_first_links)
        ):
            continue
        m2 = start_re.match(next_text)
        if m2:
            findings.append((page_num, prefix_tok, m2.group(1)))
    return findings


def find_pdf_orphan_reference_wraps(
    target: PdfReader | Path | str | Any,
    *,
    english: bool | None = None,
) -> list[tuple[int, str, str]]:
    """Scan a PdfReader, PDF path, PageObject, or positioned [(x, y, text)] spans for orphan short-ref wraps."""
    if english is True:
        pairs = _EN_ORPHAN_REF_PAIRS
    elif english is False:
        pairs = _ZH_ORPHAN_REF_PAIRS
    else:
        pairs = _ZH_ORPHAN_REF_PAIRS + _EN_ORPHAN_REF_PAIRS

    if isinstance(target, (Path, str)):
        target = PdfReader(str(target))
    if isinstance(target, PdfReader):
        resolver = _PdfStructBlockResolver(target)
        findings: list[tuple[int, str, str]] = []
        for page_num, page in enumerate(target.pages, start=1):
            for single_box, segs in _extract_page_block_segments(page, resolver):
                findings.extend(
                    _scan_segments_for_orphan_wraps(
                        segs,
                        pairs,
                        page_num,
                        single_box_block=single_box,
                    )
                )
        return findings
    if hasattr(target, "extract_text"):
        findings_page: list[tuple[int, str, str]] = []
        for single_box, segs in _extract_page_block_segments(target):
            findings_page.extend(
                _scan_segments_for_orphan_wraps(
                    segs,
                    pairs,
                    1,
                    single_box_block=single_box,
                )
            )
        return findings_page

    raw_frags: list[tuple[float, float, float, str]] = []
    for item in target:
        if len(item) == 3:
            x, y, txt = float(item[0]), float(item[1]), str(item[2]).strip()
            if txt:
                raw_frags.append((y, x, x + _estimate_span_width(txt, 10.0), txt))
        elif len(item) >= 4:
            y, x0, x1, txt = float(item[0]), float(item[1]), float(item[2]), str(item[3]).strip()
            if txt:
                raw_frags.append((y, x0, x1, txt))
    return _scan_segments_for_orphan_wraps(_group_fragments_into_segments(raw_frags), pairs, 1)


def validate_pdf_no_orphan_wraps(
    reader_or_path: PdfReader | Path | str,
    *,
    english: bool = False,
    max_report: int = 100,
) -> None:
    """Fail-closed assertion that zero narrow-column or prose short-reference orphan wraps occur."""
    wraps = find_pdf_orphan_reference_wraps(reader_or_path, english=english)
    if wraps:
        shown = wraps if len(wraps) <= max_report else wraps[:max_report]
        details = ", ".join(f"p.{p}: {a!r} / {b!r}" for p, a, b in shown)
        suffix = f" ... (+{len(wraps) - len(shown)} more)" if len(wraps) > len(shown) else ""
        raise AssertionError(f"PDF contains {len(wraps)} orphan short-reference wrap(s): {details}{suffix}")


def contains_unrendered_math(text: str) -> bool:
    """Detect genuine unrendered TeX/MathJax traces in PDF text without flagging currency ($0.06/min)
    or Appendix A's documented Markdown delimiter rule ('仅使用 $ 与 $$ 定界符' / 'use only $ and $$ delimiters')."""
    cleaned = re.sub(
        r"仅\s*使\s*用\s*\$\s*与\s*\$\$\s*定\s*界\s*符|use\s+only\s+\$\s+and\s+\$\$\s+de\s*lim\s*it\s*ers",
        "",
        text,
        flags=re.I,
    )
    if "MathJax" in cleaned or "$$" in cleaned:
        return True
    # Inline $...$ containing TeX commands or math syntax (not currency like $0.06/min or $0.15/$0.075)
    for m in re.finditer(r"(?<!\\)\$([^$\n]{1,160})(?<!\\)\$", cleaned):
        inner = m.group(1)
        if re.search(r"\\[A-Za-z]+|[_^=]|\\\{", inner):
            return True
    return bool(
        re.search(
            r"\\(?:begin|end|left|right|quad|qquad|frac|dfrac|tfrac|"
            r"mathbf|mathcal|sum_|prod_|int_|leq|geq|"
            r"alpha|beta|gamma|theta|lambda|mu|sigma|omega|varepsilon|"
            r"Delta|Gamma|Lambda|Omega|Phi|Pi|Psi|Sigma|Theta)(?![A-Za-z])",
            cleaned,
        )
    )


def pdf_marked_true(reader: PdfReader) -> bool:
    """Require a parsed PDF BooleanObject(True) at /Root /MarkInfo /Marked."""
    mark_info = reader.trailer["/Root"].get("/MarkInfo")
    if mark_info is None or not hasattr(mark_info, "get_object"):
        return False
    mark_info = mark_info.get_object()
    if not isinstance(mark_info, DictionaryObject):
        return False
    marked = mark_info.get("/Marked")
    if marked is not None and hasattr(marked, "get_object"):
        marked = marked.get_object()
    return isinstance(marked, BooleanObject) and marked.value is True


def validate_pdf_text_codepoints(text: str) -> None:
    """Reject CJK radical codepoint corruption (U+2E80..U+2FDF) from broken font ToUnicode maps."""
    radicals = re.findall(r"[\u2e80-\u2eff\u2f00-\u2fdf]", text)
    if radicals:
        codes = sorted({f"U+{ord(ch):04X}" for ch in radicals})
        raise SystemExit(f"PDF text layer contains corrupted CJK radical codepoints: {codes}")


def pdf_page_is_empty(extracted_text: str, image_count: int) -> bool:
    """Flag a page with neither searchable text nor raster/formula content."""
    return not extracted_text.strip() and image_count == 0


def pdf_page_is_sparse(extracted_text: str, image_count: int, page_no: int, *, min_chars: int = 120) -> bool:
    """Flag near-empty body pages (e.g., orphan split paragraphs or lone closing lines)."""
    visible = re.sub(r"\s+", "", extracted_text)
    return page_no > 5 and image_count == 0 and 0 < len(visible) < min_chars


def pdf_formula_index(reader: PdfReader) -> dict[int, list[tuple[int, str]]]:
    """Index verified /Formula nodes per page so vector-math pages are not misclassified as empty."""
    tree = reader.trailer["/Root"].get("/StructTreeRoot")
    if tree is None:
        return {}
    tree = tree.get_object()
    pages = {page.indirect_reference.idnum: i for i, page in enumerate(reader.pages)}
    parent_entries: dict[int, object] = {}

    def walk_nums(value) -> None:
        obj = value.get_object()
        items = obj.get("/Nums", [])
        for i in range(0, len(items), 2):
            key = int(items[i])
            if key in parent_entries:
                raise ValueError(f"Duplicate /ParentTree key {key}")
            parent_entries[key] = items[i + 1].get_object()
        for child in obj.get("/Kids", []):
            walk_nums(child)

    if "/ParentTree" in tree:
        walk_nums(tree["/ParentTree"])

    index: dict[int, list[tuple[int, str]]] = {}
    identities: set[str] = set()
    visited: set[tuple[str, int]] = set()

    def visit(value, in_table_header: bool = False) -> None:
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for child in node:
                visit(child, in_table_header)
            return
        if not isinstance(node, dict):
            return
        ref = getattr(node, "indirect_reference", None)
        key = ("indirect", ref.idnum) if ref else ("direct", id(node))
        if key in visited:
            raise ValueError("Cycle or duplicate node in /StructTreeRoot")
        visited.add(key)
        in_table_header = in_table_header or node.get("/S") == "/TH"
        if node.get("/S") == "/Formula":
            identity, speech = str(node.get("/T", "")), str(node.get("/Alt", ""))
            if (
                not re.fullmatch(r"pdf-math-\d{6}", identity)
                or identity in identities
                or not speech.strip()
                or re.search(r"[\u3400-\u9fff]", speech)
                or node.get("/ActualText") != speech
                or node.get("/Lang") != "en"
                or ref is None
            ):
                page_id = getattr(node.get("/Pg"), "idnum", None)
                raise ValueError(f"Invalid /Formula metadata for {identity!r} on page {pages.get(page_id, -1)+1}")
            for page_id, mcid in pdf_formula_paint_locations(node, in_table_header=in_table_header):
                if page_id not in pages:
                    raise ValueError(f"Formula {identity} references non-existent page")
                page_no = pages[page_id]
                parents = parent_entries.get(int(reader.pages[page_no].get("/StructParents", -1)))
                if (
                    not isinstance(parents, list)
                    or not 0 <= mcid < len(parents)
                    or parents[mcid].get_object().indirect_reference != ref
                ):
                    raise ValueError(f"Formula {identity} /ParentTree mismatch on page {page_no + 1}")
                index.setdefault(page_no, []).append((mcid, speech))
            identities.add(identity)
        if "/K" in node:
            visit(node["/K"], in_table_header)

    visit(tree.get("/K", []))
    return index


def pdf_formula_page_text(reader: PdfReader, page_no: int, nodes: list[tuple[int, str]]) -> str:
    """Return structural formula speech on page_no only when each MCID has verified paint."""
    expected = dict(nodes)
    if len(expected) != len(nodes):
        raise ValueError("Duplicate formula MCID on page")
    if not expected:
        return ""
    stack: list[int | None] = []
    entries: dict[int, int] = {}
    paint: set[int] = set()
    for operands, operation in ContentStream(reader.pages[page_no].get_contents(), reader).operations:
        if operation == b"BDC":
            props = operands[-1]
            mcid = props.get("/MCID") if isinstance(props, dict) else None
            stack.append(mcid)
            if mcid in expected:
                if operands[0] != "/Formula" or props.get("/ActualText") != expected[mcid]:
                    raise ValueError("Formula BDC role or /ActualText mismatch in page stream")
                entries[mcid] = entries.get(mcid, 0) + 1
        elif operation == b"BMC":
            stack.append(None)
        elif operation == b"EMC":
            if not stack:
                raise ValueError("Unbalanced BDC/EMC in page stream")
            stack.pop()
        elif operation in (b"f", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*", b"Do", b"Tj", b"TJ"):
            paint.update(mcid for mcid in stack if mcid in expected)
    if stack or any(entries.get(mcid) != 1 or mcid not in paint for mcid in expected):
        raise ValueError("Formula lacks unique visible paint in page stream")
    return "\n".join(expected.values())


def verify_formula_text(reader: PdfReader, page_no: int, entries: list[tuple[int, str]]) -> None:
    """Check serialized formula labels against page-local MCIDs after optimization.

    The writer emits inline dictionaries at line starts. Parse each dictionary with
    pypdf (including escaped strings). Fall back to the full operator parser when
    the layout differs. This avoids decoding every glyph path a second time.
    """
    stream = reader.pages[page_no].get_contents()
    raw = stream.get_data() if stream is not None else b""
    markers = list(re.finditer(rb"(?m)^/Formula[ \t]+(?=<<)", raw))
    if len(markers) != len(entries):
        pdf_formula_page_text(reader, page_no, entries)
        return
    expected = dict(entries)
    buf = BytesIO(raw)
    for marker in markers:
        buf.seek(marker.end())
        props = read_object(buf, reader)
        mcid = props.get("/MCID")
        if (mcid not in expected or props.get("/ActualText") != expected.pop(mcid)
                or not raw.startswith(b" BDC", buf.tell())):
            raise ValueError(f"PDF page {page_no + 1} formula MCID {mcid}: marked text mismatch")


def check_a4_page(page, page_no: int) -> None:
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    crop = getattr(page, "cropbox", page.mediabox)
    cw, ch = float(crop.width), float(crop.height)
    if float(getattr(page, "user_unit", 1)) != 1:
        raise SystemExit(f"PDF page {page_no}: unexpected physical scale")
    if hasattr(crop, "left"):
        for edge in ("left", "bottom", "right", "top"):
            diff = float(getattr(crop, edge)) - float(getattr(page.mediabox, edge))
            if not math.isfinite(diff) or abs(diff) > 2.5:
                raise SystemExit(f"PDF page {page_no}: displaced CropBox")
    rotation = int(getattr(page, "rotation", 0)) % 360
    if rotation in (90, 270):
        cw, ch = ch, cw

    def _matches_dims(w: float, h: float, target_w: float, target_h: float, tol: float = 2.5) -> bool:
        return (
            math.isfinite(w)
            and math.isfinite(h)
            and abs(w - target_w) <= tol
            and abs(h - target_h) <= tol
        )

    is_portrait_a4 = (
        _matches_dims(width, height, 595.28, 841.89)
        and _matches_dims(cw, ch, 595.28, 841.89)
    )
    is_landscape_a4 = (
        (
            _matches_dims(width, height, 841.89, 595.28)
            and _matches_dims(cw, ch, 841.89, 595.28)
        )
        or (
            rotation in (90, 270)
            and _matches_dims(width, height, 595.28, 841.89)
            and _matches_dims(cw, ch, 841.89, 595.28)
        )
    )
    if not (is_portrait_a4 or is_landscape_a4):
        raise SystemExit(
            f"PDF page {page_no} is not A4 (portrait 595.28x841.89 or landscape 841.89x595.28 pt): "
            f"media {width}x{height}, visible {cw}x{ch} pt, rotation {rotation}"
        )


def validate_pdf_structure_tags(
    reader: PdfReader,
    *,
    expected_formulas: int | None = None,
) -> dict[str, object]:
    """Verify PDF/UA structural accessibility tags, /RoleMap, /Formula, /ActualText, /LBody, and XMP."""
    root = reader.trailer["/Root"]
    if not pdf_marked_true(reader):
        raise SystemExit("PDF missing /MarkInfo /Marked true")
    tree = root.get("/StructTreeRoot")
    if not tree:
        raise SystemExit("PDF missing /StructTreeRoot")
    structure = tree.get_object()
    if not structure.get("/K") or not structure.get("/ParentTree"):
        raise SystemExit("PDF /StructTreeRoot missing /K or /ParentTree")
    role_map = structure.get("/RoleMap")
    role_map_obj = role_map.get_object() if role_map is not None and hasattr(role_map, "get_object") else role_map
    if not isinstance(role_map_obj, dict) or not role_map_obj:
        raise SystemExit("PDF /StructTreeRoot missing non-empty /RoleMap")
    if not any("/StructParents" in page for page in reader.pages):
        raise SystemExit("PDF pages missing /StructParents")
    if not root.get("/Lang"):
        raise SystemExit("PDF catalog missing /Lang")
    vp = root.get("/ViewerPreferences")
    vp_obj = vp.get_object() if vp is not None and hasattr(vp, "get_object") else vp
    display_title = vp_obj.get("/DisplayDocTitle") if isinstance(vp_obj, dict) else None
    if hasattr(display_title, "get_object"):
        display_title = display_title.get_object()
    if not (isinstance(display_title, BooleanObject) and display_title.value is True):
        raise SystemExit("PDF missing /ViewerPreferences /DisplayDocTitle true")
    meta_ref = root.get("/Metadata")
    meta_obj = meta_ref.get_object() if meta_ref is not None and hasattr(meta_ref, "get_object") else None
    if (
        meta_obj is None
        or meta_obj.get("/Type") != "/Metadata"
        or meta_obj.get("/Subtype") != "/XML"
        or not meta_obj.get_data().strip()
    ):
        raise SystemExit("PDF catalog missing valid XMP /Metadata XML stream")
    xmp_text = meta_obj.get_data().decode("utf-8", "replace")
    if (
        'xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/"' not in xmp_text
        or "<pdfuaid:part>1</pdfuaid:part>" not in xmp_text
    ):
        raise SystemExit("PDF XMP /Metadata missing PDF/UA-1 declaration (<pdfuaid:part>1</pdfuaid:part>)")

    for page_no, page in enumerate(reader.pages, 1):
        check_a4_page(page, page_no)
    for page_no, entries in pdf_formula_index(reader).items():
        verify_formula_text(reader, page_no, entries)
    formula_count = 0
    other_actual_text_count = 0
    actual_text_count = 0
    lbody_count = 0
    li_count = 0
    visited: set[tuple[str, int]] = set()

    def walk(value) -> None:
        nonlocal formula_count, actual_text_count, other_actual_text_count, lbody_count, li_count
        node = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        ref = getattr(node, "indirect_reference", None)
        key = ("indirect", ref.idnum) if ref else ("direct", id(node))
        if key in visited:
            return
        visited.add(key)
        role = node.get("/S")
        if role == "/Formula":
            formula_count += 1
        elif role == "/LBody":
            lbody_count += 1
        elif role == "/LI":
            li_count += 1
        if str(node.get("/ActualText", "")).strip():
            if role == "/Formula":
                actual_text_count += 1
            else:
                other_actual_text_count += 1
        if "/K" in node:
            walk(node["/K"])

    walk(structure.get("/K", []))

    if expected_formulas is not None:
        if formula_count != expected_formulas:
            raise SystemExit(f"PDF /Formula count mismatch: found {formula_count}, expected {expected_formulas}")
        if expected_formulas > 0 and actual_text_count < expected_formulas:
            raise SystemExit(f"PDF /ActualText count {actual_text_count} < expected {expected_formulas}")
    else:
        if formula_count <= 0:
            raise SystemExit("PDF has 0 /Formula structure nodes")
        if actual_text_count <= 0:
            raise SystemExit("PDF has 0 /ActualText nodes")
    if li_count > 0 and lbody_count <= 0:
        raise SystemExit(f"PDF has {li_count} /LI list items but 0 /LBody wrappers")

    return {
        "marked": True,
        "formula_count": formula_count,
        "actual_text_count": actual_text_count,
        "other_actual_text_count": other_actual_text_count,
        "li_count": li_count,
        "lbody_count": lbody_count,
        "role_map_keys": sorted(str(k) for k in role_map_obj),
        "has_xmp": True,
        "pdfua_part": "1",
        "lang": str(root.get("/Lang")),
    }


def _collect_body_scale_samples(
    reader: PdfReader,
    *,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
) -> list[tuple[int, float]]:
    english = lang.lower().startswith("en")
    tol = 0.1 if english else 0.05
    samples: list[tuple[int, float]] = []
    for page_number, page in enumerate(reader.pages, 1):
        def inspect(text, cm, tm, _font, font_size, _pno=page_number):
            if abs(font_size - expected_font_size) >= tol or abs(cm[1]) >= 1e-6 or abs(tm[1]) >= 1e-6:
                return
            if english:
                if len(re.findall(r"[A-Za-z]", text)) >= 12:
                    samples.append((_pno, abs(cm[0] * tm[0])))
            else:
                if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8:
                    samples.append((_pno, abs(cm[0] * tm[0])))

        page.extract_text(visitor_text=inspect)
    return samples


def validate_pdf_body_scale(
    reader: PdfReader,
    *,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
    samples: list[tuple[int, float]] | None = None,
    min_ctm: float = 0.74,
) -> float:
    """Reject Chrome whole-document shrink-to-fit (normal 96px->72pt CTM is 0.75; require >= min_ctm)."""
    if samples is None:
        samples = _collect_body_scale_samples(reader, expected_font_size=expected_font_size, lang=lang)
    if not samples:
        raise SystemExit(f"PDF missing body text scale samples at {expected_font_size}px (lang={lang})")
    too_small = [(page, round(scale, 4)) for page, scale in samples if scale < min_ctm]
    if too_small:
        raise SystemExit(f"PDF body shrunk by Chrome (CTM < {min_ctm:.2f}): {too_small[:5]}")
    return min(scale for _, scale in samples)


def validate_pdf_pages(
    reader: PdfReader,
    *,
    end_marker: str,
    min_pages: int = 1,
    expected_font_size: float = 16.0,
    lang: str = "zh-CN",
    strict_sparse: bool = False,
    min_ctm: float = 0.74,
) -> dict[str, object]:
    """Verify page count, A4 size, body scale CTM, non-empty pages, clean trailing colophon, TeX, and codepoints."""
    npages = len(reader.pages)
    if npages < min_pages:
        raise SystemExit(f"PDF page count too small: {npages} < {min_pages}")
    english = lang.lower().startswith("en")
    tol = 0.1 if english else 0.05
    scale_samples: list[tuple[int, float]] = []
    page_texts: list[str] = []
    body_texts: list[str] = []
    formula_idx: dict[int, list[tuple[int, str]]] | None = None
    sparse_pages: list[int] = []

    for page_no, page in enumerate(reader.pages, 1):
        check_a4_page(page, page_no)

        artifact_stack: list[bool] = []
        body_chunks: list[str] = []
        saw_artifact = False

        def _visit_op(op, args, _cm, _tm):
            nonlocal saw_artifact
            if op in (b"BDC", b"BMC"):
                tag = str(args[0]) if args else ""
                is_art = tag == "/Artifact"
                if is_art:
                    saw_artifact = True
                artifact_stack.append(is_art)
            elif op == b"EMC":
                if artifact_stack:
                    artifact_stack.pop()

        def _visit(text, cm, tm, _font, font_size, _pno=page_no):
            if text and not any(artifact_stack):
                body_chunks.append(text)
            if abs(font_size - expected_font_size) >= tol or abs(cm[1]) >= 1e-6 or abs(tm[1]) >= 1e-6:
                return
            if english:
                if len(re.findall(r"[A-Za-z]", text)) >= 12:
                    scale_samples.append((_pno, abs(cm[0] * tm[0])))
            else:
                if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8:
                    scale_samples.append((_pno, abs(cm[0] * tm[0])))

        try:
            text = page.extract_text(visitor_operand_before=_visit_op, visitor_text=_visit) or ""
        except TypeError:
            artifact_stack.clear()
            body_chunks.clear()
            saw_artifact = False
            text = page.extract_text(visitor_text=_visit) or ""
        body_text = "".join(body_chunks) if saw_artifact else text
        page_texts.append(text)
        body_texts.append(body_text)
        image_count = len(page.images)
        assessment = body_text
        if image_count == 0 and (not body_text.strip() or pdf_page_is_sparse(body_text, 0, page_no)):
            if formula_idx is None:
                formula_idx = pdf_formula_index(reader)
            formula_speech = pdf_formula_page_text(reader, page_no - 1, formula_idx.get(page_no - 1, []))
            if not body_text.strip() or len(re.sub(r"\s+", "", formula_speech)) >= 320:
                assessment = body_text + "\n" + formula_speech
        if pdf_page_is_empty(assessment, image_count):
            raise SystemExit(f"PDF page {page_no} is empty (no text, images, or vector formulas)")
        if pdf_page_is_sparse(assessment, image_count, page_no):
            sparse_pages.append(page_no)

    last_text = body_texts[-1]
    if norm_text(end_marker) not in norm_text(last_text):
        raise SystemExit(f"PDF final page (p{npages}) missing end marker {end_marker!r}")
    if norm_text(last_text) == norm_text(end_marker):
        raise SystemExit(f"PDF final page (p{npages}) contains ONLY the end marker (orphan trailing page)")
    last_without_marker = norm_text(last_text).replace(norm_text(end_marker), "")
    if len(last_without_marker) < 20 and len(reader.pages[-1].images) == 0:
        raise SystemExit(f"PDF final page (p{npages}) is ultra-sparse besides end marker ({len(last_without_marker)} chars)")

    if sparse_pages:
        if strict_sparse:
            raise SystemExit(f"PDF contains sparse body pages (<120 chars, 0 images): {sparse_pages[:10]}")
        print(f"[WARN] Sparse body pages (<120 chars, 0 images): {sparse_pages[:10]}")

    raw_math_pages = [(i + 1, t) for i, t in enumerate(page_texts) if contains_unrendered_math(t)]
    if raw_math_pages:
        samples_str = [
            f"p{p}: " + " | ".join(line for line in t.splitlines() if contains_unrendered_math(line))
            for p, t in raw_math_pages[:5]
        ]
        raise SystemExit("PDF text layer contains unrendered TeX:\n" + "\n".join(samples_str))

    validate_pdf_text_codepoints("\n".join(page_texts))
    min_ctm_actual = validate_pdf_body_scale(
        reader, expected_font_size=expected_font_size, lang=lang, samples=scale_samples, min_ctm=min_ctm
    )
    return {
        "pages": npages,
        "min_ctm": min_ctm_actual,
        "scale_sample_count": len(scale_samples),
        "sparse_pages": sparse_pages,
    }


def validate_destination(dest, reader: PdfReader, named: dict, pages: set) -> None:
    """Validate local PDF explicit destinations, including nullable XYZ operands."""
    dest = dest.get_object() if hasattr(dest, "get_object") else dest
    if not isinstance(dest, list):
        key = str(dest).removeprefix("/")
        if key not in named:
            raise ValueError(f"unknown destination {key}")
        dest = named[key].dest_array
    if len(dest) < 2 or dest[0] not in pages:
        raise ValueError("destination missing its local page")
    mode = str(dest[1])
    counts = {"/XYZ": 3, "/Fit": 0, "/FitB": 0, "/FitH": 1, "/FitV": 1,
              "/FitBH": 1, "/FitBV": 1, "/FitR": 4}
    if counts.get(mode) != len(dest) - 2:
        raise ValueError(f"invalid operands for {mode}")
    for coord in dest[2:]:
        if isinstance(coord, NullObject) and mode != "/FitR":
            continue
        if not isinstance(coord, (int, float)) or not math.isfinite(coord):
            raise ValueError(f"invalid coordinate for {mode}")


def validate_pdf_links(pdf_path: Path, *, reader: PdfReader | None = None) -> dict[str, int]:
    """Verify zero file:// URIs, zero broken internal /Dest links, and clean valid outline bookmarks."""
    pdf_reader = reader or PdfReader(str(pdf_path))
    named = {str(k).removeprefix("/"): v for k, v in pdf_reader.named_destinations.items()}
    page_refs = {page.indirect_reference for page in pdf_reader.pages}
    bad_file_uris: list[tuple[int, str]] = []
    broken_internal: list[tuple[int, str]] = []
    total_uri_links = 0
    total_internal_links = 0

    for page_no, page in enumerate(pdf_reader.pages, 1):
        for ref in page.get("/Annots", []):
            obj = ref.get_object()
            if obj.get("/Subtype") != "/Link":
                continue
            action = obj.get("/A")
            if action is not None and hasattr(action, "get_object"):
                action = action.get_object()
            if isinstance(action, dict) and action.get("/URI"):
                uri = str(action.get("/URI"))
                total_uri_links += 1
                if uri.startswith("file:"):
                    bad_file_uris.append((page_no, uri))
            elif "/Dest" in obj or (isinstance(action, dict) and action.get("/S") == "/GoTo"):
                total_internal_links += 1
                dest = obj.get("/Dest") if "/Dest" in obj else action.get("/D")
                try:
                    validate_destination(dest, pdf_reader, named, page_refs)
                except (ValueError, TypeError) as exc:
                    broken_internal.append((page_no, f"{dest}: {exc}"))

    if bad_file_uris:
        sample = "\n".join(f"p{p}: {u}" for p, u in bad_file_uris[:5])
        raise SystemExit(f"PDF contains {len(bad_file_uris)} local file:// link(s):\n{sample}")
    if broken_internal:
        sample = "\n".join(f"p{p}: {t}" for p, t in broken_internal[:10])
        raise SystemExit(f"PDF contains {len(broken_internal)} broken internal link(s):\n{sample}")

    bookmark_count = 0
    bad_bookmarks: list[str] = []

    def check_outline(items) -> None:
        nonlocal bookmark_count
        for item in items:
            if isinstance(item, list):
                check_outline(item)
                continue
            bookmark_count += 1
            title = str(getattr(item, "title", ""))
            if "$" in title or "\\" in title or "&amp;" in title:
                bad_bookmarks.append(f"raw syntax in title: {title!r}")
            try:
                pno = pdf_reader.get_destination_page_number(item)
            except Exception as exc:
                bad_bookmarks.append(f"unresolvable destination for {title!r}: {exc}")
                continue
            if pno is None or not 0 <= pno < len(pdf_reader.pages):
                bad_bookmarks.append(f"out-of-range page {pno} for {title!r}")

    check_outline(pdf_reader.outline)
    if bad_bookmarks:
        raise SystemExit("PDF bookmark validation failed:\n" + "\n".join(bad_bookmarks[:10]))

    return {
        "uri_links": total_uri_links,
        "internal_links": total_internal_links,
        "bookmarks": bookmark_count,
    }


def postprocess_and_validate_pdf(
    raw_pdf: Path,
    final_pdf: Path,
    *,
    html_text: str,
    outline: list[dict],
    identity: PDFInputIdentity,
    manifest: dict,
    lang: str = "zh-CN",
    creator_tool: str = "scripts/build_pdf.py",
    expected_font_size: float = 16.0,
    min_pages: int = 1,
    strict_sparse: bool = False,
    volume: str = DEFAULT_PDF_VOLUME,
) -> dict[str, object]:
    """Run full PDF/UA accessibility tagging, lossless optimization, bookmarks, and self-verification."""
    english = lang.lower().startswith("en")
    vol = normalize_pdf_volume(volume, manifest)
    sources = pdf_math_sources(html_text)
    raw_size = raw_pdf.stat().st_size

    reader = PdfReader(str(raw_pdf))
    writer = PdfWriter(clone_from=reader)

    vol_theme = _resolve_volume_theme(vol, manifest)
    vol_manifest_cfg = _lookup_volume_spec(manifest, vol)
    vol_title = str(
        vol_manifest_cfg.get("title_en" if english else "title_zh")
        or vol_theme["default_title_en" if english else "default_title_zh"]
    )
    base_title = manifest["title_en"] if english else manifest["title_zh"]
    doc_title = f"{base_title} — {vol_title}" if vol != "legacy" else base_title
    doc_subject = (
        f"{vol_title} — Omni & Speech Language Model Tutorial"
        if english
        else f"{vol_title}——全模态与语音语言模型教程"
    )
    meta = {
        "/Title": doc_title,
        "/Subject": doc_subject,
        "/Author": "omni-language-model-tutorial contributors",
        "/Creator": creator_tool,
        "/Producer": "omni-language-model-tutorial pypdf pipeline",
        "/Volume": vol,
        **identity.metadata(),
    }
    writer.add_metadata(meta)

    tagged_formulas = tag_pdf_formulas(writer, sources)
    sem_stats = normalize_pdf_semantics(
        writer,
        outline,
        lang=lang,
        creator_tool=creator_tool,
        default_title=doc_title,
    )
    n_ch, n_sec, n_sub = add_bookmarks(writer, reader, outline)
    toc_stamped = stamp_toc_page_numbers(writer, reader, outline)
    pagination_stats = stamp_running_headers_and_footers(
        writer,
        reader,
        outline,
        english=english,
        volume=vol,
        has_series_map=('class="series-map-page"' in html_text),
        has_top18_card=('id="vol-top18-glossary"' in html_text),
    )

    with final_pdf.open("wb") as fh:
        opt = write_pdf_with_object_streams(writer, fh)

    try:
        gates = volume_pdf_gates(manifest, vol)
    except KeyError:
        gates = {}
    final_size = final_pdf.stat().st_size
    max_bytes = int(gates.get("max_bytes") or manifest.get("pdf_max_bytes") or 52428800)
    warn_bytes = int(manifest.get("pdf_warn_bytes") or 0)
    min_ctm_gate = float(gates.get("min_ctm") or 0.74)
    if final_size >= max_bytes:
        raise RuntimeError(f"PDF size {final_size} exceeds budget {max_bytes}")
    if warn_bytes > 0 and final_size >= warn_bytes:
        print(
            f"[WARN] PDF size {final_size / (1024 * 1024):.2f} MiB ({final_size} bytes) "
            f"exceeds pdf_warn_bytes={warn_bytes / (1024 * 1024):.2f} MiB "
            f"(hard budget {max_bytes / (1024 * 1024):.2f} MiB): {final_pdf.name}"
        )

    final_reader = PdfReader(str(final_pdf))
    if PDFInputIdentity.from_metadata(final_reader.metadata or {}) != identity:
        raise RuntimeError("PDF lost its canonical HTML input identity after post-processing")
    page1_text = (final_reader.pages[0].extract_text() or "") if final_reader.pages else ""
    if "bilingual_complete" in page1_text:
        raise RuntimeError("PDF cover page (p1) contains raw internal phase token 'bilingual_complete'")
    if str((final_reader.metadata or {}).get("/Producer", "")) != "omni-language-model-tutorial pypdf pipeline":
        raise RuntimeError("PDF /Info /Producer does not match XMP pdf:Producer")

    tag_stats = validate_pdf_structure_tags(final_reader, expected_formulas=len(sources))
    end_marker = monograph_end_banner(manifest, english=english, volume=vol)
    page_stats = validate_pdf_pages(
        final_reader,
        end_marker=end_marker,
        min_pages=min_pages,
        expected_font_size=expected_font_size,
        lang=lang,
        strict_sparse=strict_sparse,
        min_ctm=min_ctm_gate,
    )
    link_stats = validate_pdf_links(final_pdf, reader=final_reader)
    toc_verified = validate_pdf_toc_page_numbers(final_reader, outline)
    validate_pdf_no_orphan_wraps(final_reader, english=english)

    ratio = (1.0 - final_size / raw_size) * 100.0 if raw_size > 0 else 0.0
    print(
        f"PDF optimized losslessly: {raw_size / 1024:.1f} KiB -> {final_size / 1024:.1f} KiB "
        f"(-{ratio:.1f}%), {opt['forms_deduplicated']} glyph forms, "
        f"{opt['images_recompressed']} images (-{opt['image_bytes_saved'] / 1024:.1f} KiB)"
    )
    print(
        f"PDF/UA verified: /Formula={tag_stats['formula_count']}, /ActualText={tag_stats['actual_text_count']}, "
        f"/LBody={tag_stats['lbody_count']}, /RoleMap={len(tag_stats['role_map_keys'])}, "
        f"XMP={tag_stats['has_xmp']}, min_CTM={page_stats['min_ctm']:.4f}, "
        f"bookmarks={n_ch}/{n_sec}/{n_sub} ({link_stats['bookmarks']} total), "
        f"toc_pages_stamped={len(toc_verified)}, "
        f"pagination_pages={pagination_stats['pages_stamped']}, "
        f"links={link_stats['internal_links']} internal + {link_stats['uri_links']} external"
    )
    return {
        "raw_bytes": raw_size,
        "final_bytes": final_size,
        "compression_pct": ratio,
        "tagged_formulas": tagged_formulas,
        "bookmarks": (n_ch, n_sec, n_sub),
        "bookmark_total": n_ch + n_sec + n_sub,
        "toc_page_numbers": len(toc_stamped),
        "pagination": pagination_stats,
        "semantics": sem_stats,
        "optimize": opt,
        "tags": tag_stats,
        "pages": page_stats,
        "links": link_stats,
    }


def draft_signature(identity: PDFInputIdentity, draft: Path) -> dict[str, str]:
    return {**identity.metadata(), "file_sha256": hashlib.sha256(draft.read_bytes()).hexdigest()}


def draft_current(cache: Path, draft: Path, identity: PDFInputIdentity) -> bool:
    try:
        return json.loads(cache.read_text(encoding="utf-8")) == draft_signature(identity, draft)
    except (OSError, ValueError):
        return False


def release_pdf_current(target_pdf: Path, identity: PDFInputIdentity) -> bool:
    """Return True iff an existing release PDF matches /SourceDigest and /HTMLInputSHA256."""
    try:
        if not target_pdf.is_file() or target_pdf.stat().st_size <= 0:
            return False
        existing_meta = PdfReader(str(target_pdf)).metadata or {}
        existing_id = PDFInputIdentity.from_metadata(existing_meta)
        return (
            existing_id.source_digest == identity.source_digest
            and existing_id.html_sha256 == identity.html_sha256
        )
    except Exception:
        return False


def update_pdf_manifest_entry(
    dist_dir: Path,
    *,
    manifest: dict,
    volume: str,
    english: bool,
    pdf_path: Path,
    pages: int,
    identity: PDFInputIdentity,
    creator_tool: str,
    sync_default_path: Path | None = None,
) -> Path:
    """Atomically update dist/PDF_MANIFEST.json for one volume (call while holding publication_lock)."""
    manifest_file = Path(dist_dir) / "PDF_MANIFEST.json"
    vol = normalize_pdf_volume(volume, manifest)
    vol_spec = _lookup_volume_spec(manifest, vol)
    vol_theme = _resolve_volume_theme(vol, manifest)
    vol_slug = str(vol_spec.get("slug") or vol_theme["slug"])
    lang_code = "en" if english else "zh"

    base_title = str(manifest.get("title_en" if english else "title_zh") or "")
    vol_title = str(
        vol_spec.get("title_en" if english else "title_zh")
        or vol_theme.get("default_title_en" if english else "default_title_zh")
        or vol
    )
    full_title = f"{base_title} — {vol_title}" if base_title and vol != "legacy" else (base_title or vol_title)

    raw_bytes = pdf_path.read_bytes()
    file_size = len(raw_bytes)
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    existing: dict[str, Any] = {}
    if manifest_file.is_file():
        try:
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}

    volumes_list: list[dict[str, Any]] = [
        item for item in existing.get("volumes", []) if isinstance(item, dict)
    ]

    mode_val = pdf_delivery_mode(manifest) if isinstance(manifest, dict) else "local"
    active_cfg = active_architecture(manifest) if isinstance(manifest, dict) else {}
    release_tag = (
        str(
            (active_cfg.get("pdf_release_tag") if isinstance(active_cfg, dict) else None)
            or (manifest.get("pdf_release_tag") if isinstance(manifest, dict) else None)
            or "v3.0.0"
        ).strip()
        or "v3.0.0"
    )
    active_vol_order = {
        vkey: idx
        for idx, vkey in enumerate(active_or_default_volume_keys(manifest))
    }

    def _volume_sort_index(entry: dict[str, Any]) -> int:
        raw_idx = entry.get("volume_index")
        if raw_idx is not None:
            try:
                return int(raw_idx)
            except (TypeError, ValueError):
                pass
        vol_key = str(entry.get("volume") or "")
        if vol_key in active_vol_order:
            return active_vol_order[vol_key]
        m_num = re.search(r"vol(\d+)", str(entry.get("slug") or vol_key or entry.get("id") or ""))
        if m_num:
            return int(m_num.group(1))
        return 99

    def _upsert(entry_id: str, target_path: Path, role: str) -> None:
        existing_match = next(
            (cur for cur in volumes_list if cur.get("id") == entry_id or cur.get("file") == target_path.name),
            None,
        )
        record = {
            "id": entry_id,
            "file": target_path.name,
            "path": f"dist/{target_path.name}",
            "lang": lang_code,
            "volume": vol,
            "slug": vol_slug,
            "role": role,
            "title": full_title,
            "bytes": file_size,
            "sha256": file_sha256,
            "pages": int(pages),
            "source_digest": identity.source_digest,
            "html_input_sha256": identity.html_sha256,
            "build_date": identity.build_date,
            "creator": creator_tool,
        }
        canonical_release_url = f"{REPO_HOME_URL}/releases/download/{release_tag}/{target_path.name}"
        if isinstance(existing_match, dict):
            for url_key in ("release_url", "download_url", "url"):
                prev_url = existing_match.get(url_key)
                if prev_url and "/releases/latest/download/" not in str(prev_url):
                    record[url_key] = prev_url
        if mode_val == "release-manifest" and not any(record.get(k) for k in ("release_url", "download_url", "url")):
            record["release_url"] = canonical_release_url
        for idx, cur in enumerate(volumes_list):
            if cur.get("id") == entry_id or cur.get("file") == target_path.name:
                volumes_list[idx] = record
                return
        volumes_list.append(record)

    _upsert(f"{lang_code}-{vol_slug}", pdf_path, "volume")
    if sync_default_path is not None and sync_default_path.is_file():
        _upsert(f"{lang_code}-default", sync_default_path, "compat_default")

    volumes_list.sort(
        key=lambda v: (
            _volume_sort_index(v),
            0 if v.get("lang") == "zh" else 1,
            str(v.get("id", "")),
        )
    )

    edition_val = (
        "4.0"
        if _is_v4_pdf_active(manifest)
        else ("3.0" if is_v3_active(manifest) else str(existing.get("edition") or "2.1.0-baseline"))
    )
    payload = {
        "schema_version": str(existing.get("schema_version") or "3.0"),
        "mode": mode_val,
        "edition": edition_val,
        "count": len(volumes_list),
        "volumes": volumes_list,
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        dir=dist_dir,
        prefix=f".PDF_MANIFEST-{os.getpid()}-",
        suffix=".tmp",
        delete=False,
    ) as tmp_f:
        tmp_path = Path(tmp_f.name)
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, manifest_file)
    finally:
        tmp_path.unlink(missing_ok=True)
    return manifest_file


def publish_edition(
    args,
    manifest,
    identity,
    html_text,
    outline,
    language,
    digest_fn,
    *,
    volume: str | None = None,
    min_pages_override: int | None = None,
) -> int:
    """Only explicit --html-only writes a shared, inspectable HTML. Print inputs are private."""
    english = language == "en"
    vol = normalize_pdf_volume(volume if volume is not None else getattr(args, "volume", None), manifest)
    if vol == "all":
        vol = active_or_default_volume_keys(manifest)[0]
    vol_spec = _lookup_volume_spec(manifest, vol)
    vol_slug = str(vol_spec.get("slug") or _resolve_volume_theme(vol, manifest)["slug"])
    effective_min_pages = min_pages_override if min_pages_override is not None else args.min_pages

    if args.html_only:
        if vol == DEFAULT_PDF_VOLUME:
            dest = OUT / ("combined_en.html" if english else "combined.html")
        else:
            dest = OUT / (f"combined_en_{vol_slug}.html" if english else f"combined_{vol_slug}.html")
        dest.write_bytes(html_text.encode("utf-8"))
        print(f"Wrote {dest.relative_to(ROOT)} (volume={vol}, digest={identity.source_digest}, date={identity.build_date})")
        return 0

    # Offline MathJax 3.2.2 <merror> preflight before launching headless Chrome (~1.5s vs ~150s).
    try:
        from scripts.verify_pdf_math_preflight import verify_math_sources_with_mathjax_node
    except ImportError:
        from verify_pdf_math_preflight import verify_math_sources_with_mathjax_node  # type: ignore
    if 'id="pdf-math-sources"' in html_text:
        verify_math_sources_with_mathjax_node(pdf_math_sources(html_text), require_node=False)

    primary_name = volume_pdf_filename(manifest, vol, english=english)
    sync_default_name = volume_sync_default_filename(manifest, vol, english=english)
    if sync_default_name == primary_name:
        sync_default_name = None

    # A single-level process-isolated HTML beside dist PDFs preserves the ../scripts and ../figures URLs.
    with tempfile.TemporaryDirectory(dir=OUT, prefix=f".print-{language}-{vol_slug}-{os.getpid()}-") as temp:
        work = Path(temp)
        raw, validated = work / "printed.pdf", work / "validated.pdf"
        with tempfile.NamedTemporaryFile(
            dir=OUT,
            prefix=f".combined-{language}-{vol_slug}-{os.getpid()}-",
            suffix=".html",
            delete=False,
        ) as f:
            combined = Path(f.name)
        try:
            combined.write_bytes(html_text.encode("utf-8"))
            require_unchanged_pdf_input(identity, combined, digest_fn)
            if args.fast:
                draft_suffix = f"-{vol_slug}" if vol != DEFAULT_PDF_VOLUME else ""
                draft = OUT / f"draft-{language}{draft_suffix}.pdf"
                cache = OUT / f".build-cache-{language}{draft_suffix}.json"
                if args.skip_if_unchanged and draft_current(cache, draft, identity):
                    print(f"Skip (unchanged): {draft.name} digest={identity.source_digest}")
                    return 0
            elif args.skip_if_unchanged:
                existing_primary = OUT / primary_name
                existing_default = (OUT / sync_default_name) if sync_default_name else None
                check_target = (
                    existing_primary
                    if existing_primary.is_file()
                    else (existing_default if existing_default is not None else existing_primary)
                )
                if release_pdf_current(check_target, identity):
                    stage_dir = getattr(args, "stage_directory", None)
                    dest_root = Path(stage_dir) if stage_dir is not None else OUT
                    if dest_root != OUT or not existing_primary.is_file():
                        shutil.copy2(check_target, dest_root / primary_name)
                    if sync_default_name:
                        sync_dest = dest_root / sync_default_name
                        if not release_pdf_current(sync_dest, identity):
                            shutil.copy2(check_target, sync_dest)
                    print(
                        f"Skip (unchanged): {primary_name} "
                        f"digest={identity.source_digest} html_sha256={identity.html_sha256[:12]}"
                    )
                    return 0
            print_pdf_with_chrome(combined, raw)
            require_unchanged_pdf_input(identity, combined, digest_fn)
            if args.fast:
                record = work / "cache.json"
                record.write_text(json.dumps(draft_signature(identity, raw)), encoding="utf-8")
                os.replace(raw, draft)
                os.replace(record, cache)
                print(f"Draft {draft.name}: {draft.stat().st_size / 1024:.1f} KiB (no UA tagging)")
                return 0
            creator_tool = "scripts/build_pdf_en.py" if english else "scripts/build_pdf.py"
            try:
                stats = postprocess_and_validate_pdf(
                    raw, validated, html_text=html_text, outline=outline, identity=identity, manifest=manifest,
                    lang="en-US" if english else "zh-CN",
                    creator_tool=creator_tool,
                    expected_font_size=15.5 if english else 16.0,
                    min_pages=effective_min_pages,
                    volume=vol,
                )
            except BaseException:
                snap_src = validated if validated.is_file() else (raw if raw.is_file() else None)
                if snap_src is not None:
                    try:
                        import sys as _sys
                        diag_dir = Path(os.environ.get("OMNI_PDF_DIAG_DIR", tempfile.gettempdir()))
                        diag_dir.mkdir(parents=True, exist_ok=True)
                        diag_name = (
                            f"omni_pdf_failed_{language}.pdf"
                            if vol == DEFAULT_PDF_VOLUME
                            else f"omni_pdf_failed_{language}_{vol_slug}.pdf"
                        )
                        diag_dest = diag_dir / diag_name
                        with tempfile.NamedTemporaryFile(
                            dir=diag_dir, prefix=f".omni_diag_{language}_", suffix=".pdf", delete=False
                        ) as tf:
                            tmp_diag = Path(tf.name)
                        shutil.copy2(snap_src, tmp_diag)
                        os.replace(tmp_diag, diag_dest)
                        print(
                            f"[DIAG] Fail-closed diagnostic PDF snapshot saved to {diag_dest}",
                            file=_sys.stderr,
                        )
                    except OSError:
                        pass
                raise
            from scripts.build_pdf_both import publication_lock
            dest_root = args.stage_directory or OUT
            primary_target = dest_root / primary_name
            sync_target = (dest_root / sync_default_name) if sync_default_name else None
            with publication_lock(dest_root):
                require_unchanged_pdf_input(identity, combined, digest_fn)
                if sync_target is not None:
                    sync_tmp = work / f"sync-{sync_default_name}"
                    shutil.copy2(validated, sync_tmp)
                    os.replace(validated, primary_target)
                    os.replace(sync_tmp, sync_target)
                else:
                    os.replace(validated, primary_target)
                if dest_root.resolve() == OUT.resolve():
                    update_pdf_manifest_entry(
                        dest_root,
                        manifest=manifest,
                        volume=vol,
                        english=english,
                        pdf_path=primary_target,
                        pages=int(stats["pages"]["pages"]),
                        identity=identity,
                        creator_tool=creator_tool,
                        sync_default_path=sync_target,
                    )
            sync_note = f" (+ synced {sync_target.name})" if sync_target is not None else ""
            print(
                f"Built {primary_target.name}{sync_note}: {stats['pages']['pages']} pages, "
                f"{stats['bookmark_total']} bookmarks, {stats['final_bytes']/1024:.1f} KiB, "
                f"volume={vol}, digest={identity.source_digest}, date={identity.build_date}"
            )
            return 0
        finally:
            combined.unlink(missing_ok=True)


def _resolve_build_date(args) -> str:
    if args.build_date:
        return args.build_date
    if os.environ.get("SOURCE_DATE_EPOCH"):
        return datetime.datetime.fromtimestamp(
            int(os.environ["SOURCE_DATE_EPOCH"]), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%d")
    return datetime.date.today().isoformat()


def _resolve_volume_min_pages(manifest: dict, vol: str, args_min_pages: int, total_volumes: int) -> int:
    if _is_multi_volume_pdf(manifest):
        spec = _lookup_volume_spec(manifest, vol)
        spec_gates = spec.get("pdf_gates") if isinstance(spec, dict) else None
        if isinstance(spec_gates, dict) and "min_pages" in spec_gates:
            gate_min = int(spec_gates["min_pages"])
            return args_min_pages if args_min_pages > 1 else gate_min
        try:
            gate_min = int(volume_pdf_gates(manifest, vol).get("min_pages", 1))
            return args_min_pages if args_min_pages > 1 else gate_min
        except KeyError:
            return args_min_pages if total_volumes == 1 else min(args_min_pages, 20)
    if total_volumes == 1:
        return args_min_pages
    return args_min_pages if vol == "vol1_core" else min(args_min_pages, 20)


def _build_single_volume(
    args,
    manifest: dict,
    build_date: str,
    *,
    volume: str,
    english: bool,
    html_builder,
    digest_builder,
    min_pages_override: int | None = None,
) -> int:
    vol = normalize_pdf_volume(volume, manifest)
    html_text, outline = html_builder(build_date, manifest, volume=vol)
    html_bytes = html_text.encode("utf-8")
    if args.fast:
        identity = html_input_identity(html_bytes)
    else:
        identity = verify_canonical_html_input(
            html_bytes,
            lambda d: html_builder(d, manifest, volume=vol),
            lambda: digest_builder(manifest, volume=vol),
        )
    return publish_edition(
        args,
        manifest,
        identity,
        html_text,
        outline,
        "en" if english else "zh",
        lambda: digest_builder(manifest, volume=vol),
        volume=vol,
        min_pages_override=min_pages_override,
    )


def main(argv: list[str] | None = None) -> int:
    manifest = load_manifest()
    dynamic_choices = tuple(dict.fromkeys([*VOLUME_CHOICES, *active_or_default_volume_keys(manifest)]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--build-date", default=None)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument(
        "--volume",
        choices=dynamic_choices,
        default=None,
        help="Target hardcover volume (all|vol0..vol11|v3 9-vol or v4 12-vol keys|legacy v2 keys|legacy)",
    )
    parser.add_argument("--fast", action="store_true",
                        help="Draft build: skip PDF/UA tagging, verification and lossless optimization; writes dist/draft-zh.pdf")
    parser.add_argument("--skip-if-unchanged", action="store_true",
                        help="Skip rebuilding when the target PDF matches /SourceDigest and /HTMLInputSHA256 (or dist/.build-cache-zh.json in --fast mode)")
    parser.add_argument("--stage-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    check_mathjax_assets()
    build_date = _resolve_build_date(args)
    OUT.mkdir(parents=True, exist_ok=True)

    raw_vol = args.volume if args.volume is not None else active_or_default_volume_keys(manifest)[0]
    volumes = active_or_default_volume_keys(manifest) if raw_vol == "all" else [normalize_pdf_volume(raw_vol, manifest)]
    for vol in volumes:
        min_p = _resolve_volume_min_pages(manifest, vol, args.min_pages, len(volumes))
        rc = _build_single_volume(
            args,
            manifest,
            build_date,
            volume=vol,
            english=False,
            html_builder=build_combined_html,
            digest_builder=pdf_source_digest,
            min_pages_override=min_p,
        )
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
