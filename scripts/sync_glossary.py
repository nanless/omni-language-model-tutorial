#!/usr/bin/env python3
"""Single-Source-of-Truth (SSOT) verifier and synchronizer for the bilingual glossary.

SSOT Architecture (Plan A):
  1. docs/glossary.md is the sole full 151-term bilingual dictionary SSOT
     (151 ZH `001`..`151` rows + 7 thematic groups + sorted A-Z index, plus
     151 EN `#001`..`#151` rows + 7 thematic groups + EN A-Z index with zero CJK).
  2. chapters/21_appendix-symbols-math.md (§21.3) keeps a concise Top-25
     quick-reference table plus entry links to `../docs/glossary.md` and
     `../site/glossary.html` (sync mode refreshes metadata/anchors only and
     NEVER re-inflates §21.3 back to the legacy 105-row multi-group table).
  3. chapters_en/21_appendix-symbols-math.md (§21.3) is verified in either
     its 6-group 105-row form or a condensed Top-25 single-table form.

Usage:
  python3 scripts/sync_glossary.py --check [--root <repo_dir>]
  python3 scripts/sync_glossary.py [--write] [--root <repo_dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    all_appendix_entries,
    authored_chapters,
    chapter_by_id,
    chapter_section_prefix,
    edition_cutoff_date,
    is_v3_active,
    load_manifest,
    workflow_stage,
)


_V3_PLUS_APPENDIX_A_FILES = frozenset({"38_appendix-symbols-math.md", "64_appendix-symbols-math.md"})
_V3_PLUS_APPENDIX_A_PREFIXES = frozenset({"38", "64"})


def _is_v3_appendix_a(
    root: Path = ROOT,
    *,
    app_a_file: str | None = None,
    sec_prefix: str | None = None,
) -> bool:
    """Return True when Appendix A uses the v3.0/v4.0 §A.6 (<a id="sec-38-6"> / <a id="sec-64-6">) structure."""
    if app_a_file in _V3_PLUS_APPENDIX_A_FILES or sec_prefix in _V3_PLUS_APPENDIX_A_PREFIXES:
        return True
    if app_a_file == "21_appendix-symbols-math.md" or sec_prefix == "21":
        return False
    chapters_dir = root / "chapters"
    if (chapters_dir / "64_appendix-symbols-math.md").is_file() or (
        chapters_dir / "38_appendix-symbols-math.md"
    ).is_file():
        return True
    manifest_file = root / "scripts" / "book_manifest.json"
    if manifest_file.is_file():
        manifest = load_manifest(root)
        v4 = manifest.get("v4_architecture")
        if isinstance(v4, dict) and v4.get("active") is True:
            return True
        return is_v3_active(manifest)
    return False


def _edition_cutoff(root: Path = ROOT) -> str:
    manifest_file = root / "scripts" / "book_manifest.json"
    if not manifest_file.is_file():
        return edition_cutoff_date({})
    return edition_cutoff_date(load_manifest(root))


def _get_workflow_stage(root: Path = ROOT) -> str:
    manifest_file = root / "scripts" / "book_manifest.json"
    if not manifest_file.is_file():
        return "bilingual_release"
    return workflow_stage(load_manifest(root))


def _appendix_a_spec(root: Path = ROOT) -> tuple[str, str, int]:
    """Dynamically resolve Appendix A file, section prefix, and authored chapter count.

    Prefers whichever canonical Appendix A file actually exists on disk
    (`chapters/64_appendix-symbols-math.md` or `chapters/38_appendix-symbols-math.md`)
    when manifest and disk are mid-migration, falling back to book_manifest.json.
    """
    chapters_dir = root / "chapters"
    manifest_file = root / "scripts" / "book_manifest.json"
    manifest_spec: tuple[str, str, int] | None = None
    ch_count_manifest: int | None = None
    if manifest_file.is_file():
        manifest = load_manifest(root)
        ch_count_manifest = len(authored_chapters(manifest))
        appendices = all_appendix_entries(manifest)
        app_a = next((ch for ch in appendices if ch.get("id") == "appendix_a"), None)
        if app_a is None:
            app_a = next(
                (ch for ch in appendices if "symbols" in str(ch.get("file", "")).lower()),
                None,
            )
        if app_a is None and appendices:
            app_a = appendices[0]
        if app_a is None:
            try:
                app_a = chapter_by_id("appendix_a", manifest)
            except KeyError:
                app_a = None
        if app_a is not None:
            fname = str(app_a["file"])
            sec_prefix = chapter_section_prefix(app_a)
            manifest_spec = (fname, sec_prefix, ch_count_manifest)
            if not chapters_dir.is_dir() or (chapters_dir / fname).is_file():
                return manifest_spec

    if chapters_dir.is_dir():
        disk_count = len(list(chapters_dir.glob("*.md"))) or ch_count_manifest or 26
        for preferred in ("64_appendix-symbols-math.md", "38_appendix-symbols-math.md"):
            if (chapters_dir / preferred).is_file():
                sec_prefix = preferred.split("_", 1)[0].lstrip("0") or "0"
                return preferred, sec_prefix, disk_count
        matches = sorted(chapters_dir.glob("*appendix*symbols*.md"))
        if matches:
            fname = matches[-1].name
            m = re.match(r"^([0-9]{2}[a-z]?)_", fname)
            if m:
                raw_prefix = m.group(1).lstrip("0")
                sec_prefix = (
                    raw_prefix
                    if raw_prefix and not raw_prefix[0].isalpha()
                    else f"0{raw_prefix}"
                )
            else:
                sec_prefix = "21"
            return fname, sec_prefix, disk_count

    if manifest_spec is not None:
        return manifest_spec

    return "21_appendix-symbols-math.md", "21", 26


def _ch_app_a_zh_replacements(sec_prefix: str = "21") -> list[tuple[str, str]]:
    return [
        (
            "| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音数据容易把模型原本聪明的文本推理忘光；按 `15%～30%` 混回纯文本语料可稳住智商 | — | Ch 11, Ch 12 §12.1 |",
            f"| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音易遗忘文本推理；均衡 SFT 按 `15%～30%`、持续预训练或重音频 LoRA 约 `50%` 混回纯文本语料稳住智商（见[§{sec_prefix}.1.3 符号总表](#sec-{sec_prefix}-1-3)） | — | Ch 11 §11.5, Ch 12 §12.1 |",
        ),
    ]


def _ch_app_a_en_replacements(sec_prefix: str = "21") -> list[tuple[str, str]]:
    return [
        (
            "| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mixing back `15–30%` pure text replay preserves core intelligence | — | Ch 11, Ch 12 §12.1 |",
            f"| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mix back `15–30%` pure text replay for balanced SFT, or `~50%` for continual pretraining / heavy-audio LoRA (see [§{sec_prefix}.1.3 Table 6](#sec-{sec_prefix}-1-3)) | — | Ch 11, Ch 12 §12.1 |",
        ),
    ]

CJK_FULLWIDTH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]"
)
CJK_RE = CJK_FULLWIDTH_RE
MAX_CH20_BYTES = 1024 * 1024
MIN_GLOSSARY_TERMS = 151
EXPECTED_TOP25_COUNT = 25


def _is_contiguous_term_ids(ids: list[str], *, min_count: int = MIN_GLOSSARY_TERMS) -> bool:
    """Return True iff IDs form a contiguous 001..N sequence with N >= min_count."""
    if len(ids) < min_count:
        return False
    return ids == [f"{i:03d}" for i in range(1, len(ids) + 1)]


def normalize_glossary_term_record(item: dict[str, object]) -> dict[str, object]:
    """Preserve all glossary SSOT fields including optional v3 card/tooltip metadata."""
    record = dict(item)
    for opt_key in ("volume", "top18_rank", "plain_zh", "plain_en"):
        if opt_key in item:
            record[opt_key] = item[opt_key]
    return record


def extract_glossary_ssot_cards(data: dict[str, object]) -> list[dict[str, object]]:
    """Extract glossary term records with optional volume, top18_rank, and plain_zh/plain_en intact."""
    raw_terms = data.get("terms")
    if not isinstance(raw_terms, list):
        return []
    return [normalize_glossary_term_record(item) for item in raw_terms if isinstance(item, dict)]

# Plan A contract: Appendix A ZH §21.3 Top-25 quick-reference rows anchored to docs/glossary.md SSOT IDs.
APPENDIX_A_TOP25_SPECS: list[dict[str, object]] = [
    {
        "zh_term": "模态速率鸿沟",
        "glossary_ids": ("019",),
        "abbrev": "—",
        "top25_def_anchors": ("波形", "语音帧", "文本", "量级"),
        "glossary_zh_anchors": {"019": ("波形", "声学帧", "文本", "数量级")},
    },
    {
        "zh_term": "语音税",
        "glossary_ids": ("022",),
        "abbrev": "—",
        "top25_def_anchors": ("文字", "推理", "语音", "掉分"),
        "glossary_zh_anchors": {"022": ("纯文本", "推理", "口语音频")},
    },
    {
        "zh_term": "对数梅尔频谱图",
        "glossary_ids": ("011",),
        "abbrev": "Log-Mel",
        "top25_def_anchors": ("人耳", "功率谱", "对数", "80/128"),
        "glossary_zh_anchors": {"011": ("人耳", "功率谱", "对数")},
    },
    {
        "zh_term": "残差向量量化",
        "glossary_ids": ("038",),
        "abbrev": "RVQ",
        "top25_def_anchors": ("码本", "残差"),
        "glossary_zh_anchors": {"038": ("码本", "残差", "$Q$")},
    },
    {
        "zh_term": "分裂残差向量量化",
        "glossary_ids": ("042",),
        "abbrev": "Split-RVQ",
        "top25_def_anchors": ("语义", "声学", "残差", "Mimi"),
        "glossary_zh_anchors": {"042": ("语义", "声学", "残差", "解耦")},
    },
    {
        "zh_term": "有限标量量化",
        "glossary_ids": ("039",),
        "abbrev": "FSQ",
        "top25_def_anchors": ("码本", "整数格点", "隐式词表"),
        "glossary_zh_anchors": {"039": ("无码本", "整数格点", "笛卡尔积")},
    },
    {
        "zh_term": "互补重叠相加流式解码",
        "glossary_ids": ("047",),
        "abbrev": "OLA",
        "top25_def_anchors": ("1", "淡出淡入", "边界"),
        "glossary_zh_anchors": {"047": ("和为 1", "淡入淡出", "边界")},
    },
    {
        "zh_term": "分组查询注意力",
        "glossary_ids": ("048",),
        "abbrev": "GQA",
        "top25_def_anchors": ("查询头", "共享", "KV", "repeat"),
        "glossary_zh_anchors": {"048": ("查询头", "共享", "KV")},
    },
    {
        "zh_term": "三维时间对齐旋转位置编码",
        "glossary_ids": ("054",),
        "abbrev": "TMRoPE",
        "top25_def_anchors": ("文本", "音频", "视频", "40 ms"),
        "glossary_zh_anchors": {"054": ("文本", "音频", "视频", "物理时间")},
    },
    {
        "zh_term": "多码本延迟排布模式",
        "glossary_ids": ("050",),
        "abbrev": "—",
        "top25_def_anchors": ("码本", "并行", "因果"),
        "glossary_zh_anchors": {"050": ("码本", "并行", "q-1")},
    },
    {
        "zh_term": "思考者-发声者解耦架构",
        "glossary_ids": ("053",),
        "abbrev": "Thinker–Talker",
        "top25_def_anchors": ("Thinker", "Talker", "低延迟"),
        "glossary_zh_anchors": {"053": ("Thinker", "Talker", "解耦")},
    },
    {
        "zh_term": "连接主义时序分类",
        "glossary_ids": ("057",),
        "abbrev": "CTC",
        "top25_def_anchors": ("$\\varnothing$", "空白符", "折叠", "ASR"),
        "glossary_zh_anchors": {"057": ("$\\varnothing$", "空白符", "折叠")},
    },
    {
        "zh_term": "最优传输条件流匹配",
        "glossary_ids": ("066",),
        "abbrev": "OT-CFM",
        "top25_def_anchors": ("高斯噪声", "匀速", "欧拉"),
        "glossary_zh_anchors": {"066": ("高斯噪声", "直线", "速度")},
    },
    {
        "zh_term": "无分类器引导",
        "glossary_ids": ("068",),
        "abbrev": "CFG",
        "top25_def_anchors": ("$w_{\\mathrm{cfg}}$", "条件", "无条件"),
        "glossary_zh_anchors": {"068": ("$w_{\\mathrm{cfg}}$", "有条件", "无条件")},
    },
    {
        "zh_term": "全双工五态决策状态机",
        "glossary_ids": ("094",),
        "abbrev": "5-State FSM",
        "top25_def_anchors": ("空闲", "倾听", "等待", "发言", "双讲", "WAIT/DUAL"),
        "glossary_zh_anchors": {"094": ("空闲", "倾听", "等待", "发言", "双讲")},
    },
    {
        "zh_term": "语义轮次结束预测",
        "glossary_ids": ("097",),
        "abbrev": "EOT",
        "top25_def_anchors": ("换气", "停顿", "TOR"),
        "glossary_zh_anchors": {"097": ("换气", "停顿", "提问完毕")},
    },
    {
        "zh_term": "执行代际围栏与幻影回滚",
        "glossary_ids": ("105", "109"),
        "abbrev": "—",
        "top25_def_anchors": ("$g_j$", "代际", "幻影"),
        "glossary_zh_anchors": {
            "105": ("$g_j$", "代际", "$r < g_j$"),
            "109": ("打断", "未播出", "裁剪"),
        },
    },
    {
        "zh_term": "灾难性遗忘与文本回放",
        "glossary_ids": ("083",),
        "abbrev": "—",
        "top25_def_anchors": ("15%～30%", "50%", "纯文本", "#sec-{sec}-1-3"),
        "glossary_zh_anchors": {"083": ("15%～30%", "50%", "纯文本")},
    },
    {
        "zh_term": "群体相对与序列策略优化",
        "glossary_ids": ("087", "088"),
        "abbrev": "GRPO / GSPO",
        "top25_def_anchors": ("组内", "GSPO", "几何均值", "MoE"),
        "glossary_zh_anchors": {
            "087": ("价值", "组内", "优势"),
            "088": ("几何均值", "MoE"),
        },
    },
    {
        "zh_term": "可微奖励优化",
        "glossary_ids": ("090",),
        "abbrev": "DiffRO",
        "top25_def_anchors": ("Gumbel-Softmax", "冻结", "奖励"),
        "glossary_zh_anchors": {"090": ("Gumbel-Softmax", "冻结", "奖励")},
    },
    {
        "zh_term": "三子系统异构混合精度量化",
        "glossary_ids": ("114",),
        "abbrev": "—",
        "top25_def_anchors": ("海森", "4–8 bit", "FP16"),
        "glossary_zh_anchors": {"114": ("曲率", "FP16", "INT4–8")},
    },
    {
        "zh_term": "量化词义盲点",
        "glossary_ids": ("116",),
        "abbrev": "—",
        "top25_def_anchors": ("量化", "WER", "声调"),
        "glossary_zh_anchors": {"116": ("量化", "WER", "声调")},
    },
    {
        "zh_term": "实时率与首音抵达延迟",
        "glossary_ids": ("020", "111"),
        "abbrev": "RTF / TTFA",
        "top25_def_anchors": ("RTF", "$D_{\\mathrm{hop}}$", "<1", "TTFA"),
        "glossary_zh_anchors": {
            "020": ("$D_{\\mathrm{hop}}$", "\\mathrm{RTF} < 1"),
            "111": ("首", "音频", "延迟"),
        },
    },
    {
        "zh_term": "原声 vs. 重建音色相似度",
        "glossary_ids": ("121",),
        "abbrev": "SIM-o / SIM-r",
        "top25_def_anchors": ("SIM-o", "SIM-r", "克隆"),
        "glossary_zh_anchors": {"121": ("SIM-o", "SIM-r", "音色克隆")},
    },
    {
        "zh_term": "一阶全景声与吸收态掩码离散扩散",
        "glossary_ids": ("127", "132"),
        "abbrev": "FOA / MDLM",
        "top25_def_anchors": ("FOA", "四通道", "3D", "MDLM", "[M]"),
        "glossary_zh_anchors": {
            "127": ("$W_{\\mathrm{FOA}}$", "四通道", "三维"),
            "132": ("[MASK]", "并行", "掩码"),
        },
    },
]

ZH_020_NEW = (
    "| `020` | **实时率** | Real-Time Factor (RTF) "
    "| 模型生成或处理一段音频所耗费的物理挂钟时间与该段音频自身物理时长之比（流式按新增帧移时长 $D_{\\mathrm{hop}}$ 归一化，服务要求 $\\mathrm{RTF} < 1$）。 "
    "| `Ch 1 §1.4` |"
)

ZH_083_NEW = (
    "| `083` | **灾难性遗忘与文本回放锚定** | Catastrophic Forgetting & Text Replay Anchoring "
    "| 接入声学模态训练时按比例混入高质量纯文本指令与预训练语料（均衡 SFT 取 `15%～30%`，持续预训练或重音频 LoRA 约 `50%`），锁住基座语言推理能力的防退化策略。 "
    "| `Ch 23 §23.2 / Ch 24 §24.1` |"
)

CH20_ZH_SEC20_3_REPLACEMENTS: list[tuple[str, str]] = [
    (
        "| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音数据容易把模型原本聪明的文本推理忘光；按 `15%～30%` 混回纯文本语料可稳住智商 | — | Ch 11, Ch 12 §12.1 |",
        "| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音数据容易把模型原本聪明的文本推理忘光；均衡 SFT 按 `15%～30%`、持续预训练或重音频 LoRA 约 `50%` 混回纯文本语料可稳住智商（见[§21.1.3 表 6](#sec-21-1-3)） | — | Ch 11, Ch 12 §12.1 |",
    ),
]

CH20_EN_SEC20_3_REPLACEMENTS: list[tuple[str, str]] = [
    (
        "| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mixing back `15–30%` pure text replay preserves core intelligence | — | Ch 11, Ch 12 §12.1 |",
        "| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mix back `15–30%` pure text replay for balanced SFT, or `~50%` for continual pretraining / heavy-audio LoRA (see [§21.1.3 Table 6](#sec-21-1-3)) | — | Ch 11, Ch 12 §12.1 |",
    ),
]

EN_GROUPS: list[tuple[str, str, str, int, int]] = [
    ("en-group-1", "1. Signal Processing, Math Foundations and Acoustic Front-Ends (Vol.0 and Chapters 1–5)", "Vol.0 & Ch 1–5", 1, 30),
    ("en-group-2", "2. Neural Audio Codecs, Discrete Quantizers and Streaming Vocoders (Chapter 17)", "Ch 17", 31, 47),
    ("en-group-3", "3. ASR, TTS, Multi-Stream Omni Backbones and Audio-Visual Generation (Chapters 6–16, 35–36)", "Ch 6–16, 35–36", 48, 78),
    ("en-group-4", "4. Data Engineering, Multimodal Pretraining, Preference Optimization and Audio RL (Chapters 23–26, 29)", "Ch 23–26, 29", 79, 92),
    ("en-group-5", "5. Full-Duplex Spoken Dialogue and Real-Time Voice Agent Engineering (Chapters 3, 18–21)", "Ch 3, 18–21", 93, 109),
    ("en-group-6", "6. Streaming Serving, Heterogeneous Edge Quantization and Evaluation Benchmarks (Chapters 22, 31–34)", "Ch 22, 31–34", 110, 124),
    ("en-group-7", "7. Spatial Acoustics, Continuous Diffusion, Safety, Embodied Avatars, Clinical/Scientific Audio and Proofs (Chapters 27–28, 35, 37, App A–C and Web Ext.)", "Ch 27–28, 35, 37, App A–C & Web Ext.", 125, 151),
]

# Canonical English SSOT: id -> (term, one_sentence_definition_and_pitfall, canonical_chapter)
EN_ENTRIES: dict[str, tuple[str, str, str]] = {
    # Group 1 (#001–#030)
    "001": ("Nyquist Sampling Theorem", "Requires sampling rate $f_s > 2 f_{\\max}$ strictly above twice the highest signal frequency; otherwise high-frequency energy folds irreversibly into false low-frequency aliases.", "`Ch 2 §2.1`"),
    "002": ("Spectral Aliasing", "Irreversible distortion where undersampled frequencies above the Nyquist limit $f_s/2$ mirror periodically back into the baseband and masquerade as lower tones.", "`Ch 2 §2.1`"),
    "003": ("Pulse-Code Modulation (PCM)", "Digital audio format that samples a continuous waveform at a fixed rate and uniformly quantizes each amplitude into discrete integer levels.", "`Ch 2 §2.1`"),
    "004": ("Signal-to-Quantization-Noise Ratio (SQNR)", "Ratio in dB of signal power to uniform rounding-noise power, gaining roughly $6.02\\ \\mathrm{dB}$ per additional bit of PCM precision (`16-bit` reaches `~98.09 dB`).", "`Ch 2 §2.1`"),
    "005": ("Crest Factor (CF)", "Ratio of peak waveform amplitude to RMS amplitude; natural speech with pauses and plosives typically exceeds a full-scale sine wave by $9\\text{–}15\\ \\mathrm{dB}$.", "`Ch 2 §2.1`"),
    "006": ("Numerically Stable Softmax", "Exact identity subtracting $m = \\max_k z_k$ from logits before exponentiation, eliminating half-precision floating-point `exp` overflow without altering probabilities.", "`Ch 2 §2.6`"),
    "007": ("Kullback–Leibler Divergence (KL)", "Asymmetric information divergence measuring extra coding cost of an approximation relative to a target distribution; forward KL is mass-covering while reverse KL is mode-seeking.", "`Ch 2 §2.6 / Ch 25 §25.2`"),
    "008": ("Short-Time Fourier Transform (STFT)", "Linear time–frequency transform applying a sliding analysis window to map a non-stationary 1D waveform into complex spectral matrix $X[k,\\ell]$.", "`Ch 2 §2.3`"),
    "009": ("Nonzero Overlap-Add (NOLA)", "Necessary and sufficient denominator condition $\\sum_\\ell w^2[n - \\ell H] > 0$ ensuring weighted inverse STFT can reconstruct the time-domain waveform everywhere.", "`Ch 2 §2.3`"),
    "010": ("Constant Overlap-Add (COLA)", "Special overlap condition where shifted analysis/synthesis window weights (or squared weights) sum to a flat constant, guaranteeing ripple-free reconstruction.", "`Ch 2 §2.3`"),
    "011": ("Log-Mel Spectrogram", "Classic auditory time–frequency representation aggregating power spectra through a triangular Mel filterbank (fine at lows, coarse at highs) followed by logarithmic compression.", "`Ch 2 §2.4`"),
    "012": ("Causal Dilated 1D Convolution", "Sequence convolution that left-pads only past samples and skips inputs by a dilation factor, combining strict streaming causality with a wide receptive field.", "`Ch 2 §2.6`"),
    "013": ("Scaled Dot-Product Attention", "Core sequence-mixing operator normalizing query–key inner products by $1/\\sqrt{d_k}$ before aggregating value vectors; omitting the scale saturates softmax gradients.", "`Ch 2 §2.6`"),
    "014": ("Rotary Position Embedding (RoPE)", "Rotates paired query and key dimensions in the 2D complex plane by position-dependent angles so attention dot products depend solely on relative offset.", "`Ch 2 §2.6 / Ch 12 §12.3`"),
    "015": ("Audio Language Model (ALM)", "Foundation generative model that natively ingests and outputs general audio sequences encompassing speech, music, and environmental sound events.", "`Ch 1 §1.1`"),
    "016": ("Speech Language Model (SLM)", "Sequence understanding and generation model focused specifically on human speech waveforms or discrete spoken representations.", "`Ch 1 §1.1`"),
    "017": ("Spoken Dialogue Model (SDM)", "Interactive end-to-end conversational model tailored for live bidirectional turn-taking, pauses, barge-ins, and paralinguistic cues.", "`Ch 1 §1.1`"),
    "018": ("Omni Language Model (OLM)", "Any-to-any foundation model aligning and generating text, speech, general audio, images, and video streams inside a single unified backbone.", "`Ch 1 §1.1`"),
    "019": ("Modality Rate Mismatch", "Multi-order-of-magnitude sequence density gap separating raw waveforms (tens of kHz), acoustic frames ($12.5\\text{–}100\\ \\mathrm{Hz}$), and text ($2\\text{–}5\\ \\mathrm{tok/s}$).", "`Ch 1 §1.2`"),
    "020": ("Real-Time Factor (RTF)", "Wall-clock compute time divided by audio duration (normalized strictly by new hop duration $D_{\\mathrm{hop}}$ in streaming mode); real-time serving requires $\\mathrm{RTF} < 1$.", "`Ch 1 §1.4`"),
    "021": ("Voice-to-Voice Latency (V2V)", "End-to-end physical wait time from the user's final syllable to the first audible sample of the system's spoken reply (`<500 ms` natural target).", "`Ch 1 §1.4`"),
    "022": ("Voice Tax", "Accuracy drop in reasoning or instruction following when the same multimodal backbone processes spoken audio rather than equivalent clean text.", "`Ch 1 §1.4`"),
    "023": ("Cepstral Mean and Variance Normalization (CMVN)", "Per-utterance or streaming z-normalization across time frames that subtracts mean and divides by std to cancel microphone gain and steady channel tilt.", "`App A §A.6 / App B §B.3`"),
    "024": ("Mel-Frequency Cepstral Coefficients (MFCC)", "Compact acoustic features formed by applying an orthogonal DCT-II transform to Log-Mel energies and keeping the low-order spectral envelope coefficients.", "`Ch 2 §2.5`"),
    "025": ("SpecAugment", "Training-time regularization that randomly masks contiguous time-frame bands and frequency-channel bands on the Log-Mel spectrogram.", "`Ch 10 §10.1`"),
    "026": ("Self-Supervised Speech Representation Learning (Speech SSL)", "Pre-training paradigm (e.g., HuBERT, WavLM) learning phonetic and semantic structure from unlabeled speech via masked frame prediction or pseudo-label clustering.", "`Ch 5 §5.1`"),
    "027": ("2D Convolutional Subsampling Front-End", "Encoder entry block applying strided 2D convolutions across Mel time and frequency axes to compress $100\\ \\mathrm{Hz}$ frames down to $25\\text{–}6.25\\ \\mathrm{Hz}$.", "`Ch 4 §4.1`"),
    "028": ("Cross-Modal Audio Adapter / Projector", "Bridge module using frame-stacking linear layers, convolutions, or cross-attention to downsample acoustic encoder features into the LLM embedding space.", "`Ch 4 §4.5`"),
    "029": ("Continuous Integrate-and-Fire (CIF)", "Dynamic frame-compression mechanism that accumulates nonnegative frame weights until crossing threshold $1.0$, emitting soft-aligned acoustic token boundaries.", "`Ch 4 §4.5 / Ch 6 §6.5`"),
    "030": ("Window-Level Querying Transformer (Q-Former)", "Adapter that applies cross-attention with a few learnable query vectors inside fixed local audio windows to emit compact fixed-size bottleneck tokens.", "`Ch 4 §4.5`"),

    # Group 2 (#031–#047)
    "031": ("Neural Audio Codec", "Encoder–quantizer–decoder neural network compressing waveforms into low-bitrate discrete audio tokens while reconstructing high-fidelity audio.", "`Ch 17 §17.2`"),
    "032": ("Multi-Resolution STFT Loss (MR-STFT)", "Waveform reconstruction loss combining spectral convergence and log-magnitude errors across multiple window and hop sizes to balance harmonics and transients.", "`Ch 17 §17.2`"),
    "033": ("Multi-Period & Multi-Scale Discriminator (MPD/MSD)", "Adversarial discriminators folding waveforms by prime periods and downsampling across scales to eliminate periodic phase artifacts in neural vocoders.", "`Ch 17 §17.2`"),
    "034": ("Vector-Quantized Variational Autoencoder (VQ-VAE)", "Autoencoder mapping continuous latent vectors to discrete indices in a finite codebook via nearest-neighbor lookup to construct an audio vocabulary.", "`Ch 17 §17.2`"),
    "035": ("Straight-Through Estimator (STE)", "Gradient approximation running non-differentiable nearest-neighbor rounding in the forward pass while copying decoder input gradients directly back to the encoder.", "`Ch 17 §17.2`"),
    "036": ("EMA Codebook Update", "Training update replacing raw codebook gradients with exponential moving averages of assigned vector counts and sums to stabilize discrete latent learning.", "`Ch 17 §17.2`"),
    "037": ("Codebook Collapse & Dead-Code Reset", "Degeneration where most codebook entries go unused and effective vocabulary entropy collapses, mitigated by re-seeding idle entries near active batch samples.", "`Ch 17 §17.2`"),
    "038": ("Residual Vector Quantization (RVQ)", "Cascaded $Q$-stage quantizer where stage $q$ encodes the residual error left by stages $1\\dots q-1$, achieving exponential capacity at linear codebook cost.", "`Ch 17 §17.2`"),
    "039": ("Finite Scalar Quantization (FSQ)", "Codebook-free quantizer bounding and rounding each low-dimensional latent coordinate onto fixed integer levels, eliminating lookup tables and codebook collapse.", "`Ch 17 §17.2`"),
    "040": ("Lookup-Free Quantization (LFQ)", "Scalar-product quantizer projecting each dimension independently onto binary signs $\\{-1, +1\\}$ with entropy regularization to drive full implicit vocabulary usage.", "`Ch 17 §17.2`"),
    "041": ("Binary Spherical Quantization (BSQ)", "Implicit bounded-distortion quantizer projecting features onto the unit hypersphere before applying binary quantization at normalized hypercube vertices.", "`Ch 17 §17.3`"),
    "042": ("Split Residual Vector Quantization (Split-RVQ)", "Architecture separating the first semantic-distillation codebook from parallel acoustic residual codebooks along distinct gradient paths (e.g., Mimi).", "`Ch 17 §17.3`"),
    "043": ("Semantic-Acoustic Distillation", "Training scheme using SSL teachers such as WavLM to steer early codebook layers toward semantic content while freeing deeper layers for timbre and room tone.", "`Ch 17 §17.3`"),
    "044": ("Ultra-Low-Bitrate Tonal $f_0$ Collapse", "Distortion trap at extreme bitrates where semantic bottlenecks flatten pitch slopes and contours, causing lexical tone confusion in languages like Mandarin.", "`Ch 17 §17.2`"),
    "045": ("Checkerboard Upsampling Artifact", "Periodic high-frequency metallic buzz caused by uneven overlap when transposed-convolution kernel width is not divisible by its stride.", "`Ch 17 §17.4`"),
    "046": ("Snake Periodic Activation", "Activation function $x + \\alpha^{-1}\\sin^2(\\alpha x)$ adding a learnable periodic bias so neural vocoders extrapolate fundamental pitch harmonics cleanly.", "`Ch 17 §17.4`"),
    "047": ("Complementary Overlap-Add Streaming Decoding", "Chunked streaming vocoder protocol applying fade-out/fade-in windows summing to `1` across chunk overlaps to suppress boundary phase clicks.", "`Ch 17 §17.4`"),

    # Group 3 (#048–#078)
    "048": ("Grouped-Query Attention (GQA)", "Shares one key–value head across multiple query heads, slashing streaming KV-cache memory and bandwidth while preserving accuracy; expand with `repeat`, never `tile`.", "`Ch 2 §2.6 / Ch 12 §12.5`"),
    "049": ("Flattened Multi-Codebook Interleaving", "Unrolls $Q$ codec streams per frame into one causal sequence of length $T\\cdot Q$, trading simplicity for quadratic $Q^2$ attention growth.", "`Ch 12 §12.1 / Ch 19 §19.4`"),
    "050": ("Multi-Stream Delay Pattern", "Staggers acoustic codebook stream $q$ by $q-1$ steps relative to stream 1 so parallel generation preserves causal inter-codebook conditioning without lengthening $T$.", "`Ch 12 §12.1 / Ch 19 §19.1`"),
    "051": ("RQ-Transformer (Temporal + Depth Transformer)", "Two-level hierarchy pairing a slow temporal Transformer across frames with a lightweight depth Transformer expanding $Q$ codebooks inside each frame.", "`Ch 12 §12.1 / Ch 19 §19.1`"),
    "052": ("Inner Monologue Text Prefix", "Predicts aligned text tokens just before semantic and acoustic audio tokens at each step, anchoring long-horizon semantic coherence and spelling accuracy.", "`Ch 19 §19.1`"),
    "053": ("Thinker–Talker Decoupled Architecture", "Separates the heavy cross-modal reasoning backbone (Thinker) from the lightweight low-latency acoustic synthesis module (Talker) for independent scaling.", "`Ch 13 §13.2 / Ch 17 §17.1`"),
    "054": ("Time-Aligned Multimodal RoPE (TMRoPE)", "Splits rotary dimensions across shared physical wall-clock time plus spatial height/width axes so text, audio, and video align on one real-time grid.", "`Ch 12 §12.3`"),
    "055": ("Sparse Mixture-of-Experts (MoE)", "Routes each token to only Top-$k$ feed-forward experts, multiplying parameter capacity while keeping per-token active FLOPs roughly constant.", "`Ch 12 §12.4 / Ch 13 §13.2`"),
    "056": ("Gated DeltaNet Hybrid Attention", "Interleaves linear-time gated state-space delta updates with periodic global attention layers to support ultra-long audio-visual contexts efficiently.", "`Ch 12 §12.5`"),
    "057": ("Connectionist Temporal Classification (CTC)", "Alignment-free sequence loss introducing a blank symbol $\\varnothing$ and summing all monotonic frame paths that collapse to the target transcript via dynamic programming.", "`Ch 6 §6.2`"),
    "058": ("Recurrent Neural Network Transducer (RNN-T)", "Low-latency streaming ASR architecture combining acoustic encoder, prediction network, and 2D time–label joint grid to emit multiple tokens per frame.", "`Ch 6 §6.4`"),
    "059": ("Token-and-Duration Transducer (TDT)", "Jointly predicts output tokens and frame-skip durations, jumping past consecutive blanks to accelerate decoding steps substantially.", "`Ch 6 §6.4 / Ch 7 §7.3`"),
    "060": ("Inverse Text Normalization (ITN)", "Deterministic post-processing stage converting spoken ASR phrases for numbers, dates, currencies, and acronyms into standard written notation.", "`Ch 8 §8.2`"),
    "061": ("Code-Switching & Mixed Error Rate (MER)", "Modeling and evaluation framework for intra-sentence multilingual speech, scoring Chinese characters individually and English words whole to avoid tokenization bias.", "`Ch 8 §8.2 / Ch 31 §31.3`"),
    "062": ("Permutation Invariant Training (PIT)", "Resolves multi-speaker label ambiguity by evaluating all output-to-target channel permutations and backpropagating only the minimum-loss pairing.", "`Ch 9 §9.2`"),
    "063": ("Serialized Output Training (SOT)", "Concatenates overlapping multi-speaker transcripts chronologically by utterance onset with special separators into a single sequence for attention decoders.", "`Ch 9 §9.2`"),
    "064": ("Speaker Diarization (SD)", "Task of partitioning multi-speaker recordings into time segments and clustering them to answer 'who spoke when'.", "`Ch 9 §9.2`"),
    "065": ("Repetition-Aware Sampling (RAS)", "Decoding guard monitoring recent token repetition windows and dynamically backing off sampling probabilities to prevent autoregressive speech loops.", "`Ch 35 §35.1`"),
    "066": ("Optimal-Transport Conditional Flow Matching (OT-CFM)", "Generative framework defining straight constant-velocity paths from Gaussian noise to target audio features so networks regress velocity fields directly.", "`Ch 35 §35.2`"),
    "067": ("Sway Sampling Schedule", "Non-uniform ODE time schedule concentrating integration steps near high-curvature onset regions to boost clarity during few-step Euler flow sampling.", "`Ch 35 §35.2`"),
    "068": ("Classifier-Free Guidance (CFG)", "Inference extrapolation pushing conditional predictions away from unconditional predictions by scale $w_{\\mathrm{cfg}}$ to strengthen text and timbre adherence.", "`Ch 35 §35.2`"),
    "069": ("Zero-Shot Voice Cloning", "Synthesizing arbitrary new text in an unseen speaker's timbre and prosody from just a few seconds of reference audio without gradient fine-tuning.", "`Ch 35 §35.1`"),
    "070": ("Grapheme-to-Phoneme Conversion (G2P)", "Linguistic front-end disambiguating written text in context (e.g., polyphones and heteronyms) into exact pronunciation phoneme and tone sequences.", "`Ch 17 §17.1 / Ch 35 §35.1`"),
    "071": ("Segmentation-Free Goodness of Pronunciation (GOP-SF)", "Non-native pronunciation metric marginalizing frame-level acoustic posteriors directly without brittle external forced phoneme boundaries.", "`Ch 35 §35.2`"),
    "072": ("Contrastive Language-Audio Pretraining (CLAP)", "Dual-encoder cross-modal retrieval and zero-shot classification backbone aligning paired audio and text onto a shared unit hypersphere via symmetric InfoNCE.", "`Ch 10 §10.3`"),
    "073": ("Audio Chain-of-Thought Inverted Scaling", "Failure mode where verbose ungrounded text reasoning chains dilute early acoustic attention weights, lowering audio QA accuracy as chain length grows.", "`Ch 15 §15.1`"),
    "074": ("Audio Sparse Autoencoder (AudioSAE)", "Mechanistic interpretability tool decomposing polysemantic hidden activations into overcomplete sparse dictionary features for hallucination diagnosis and steering.", "`Ch 16 §16.3`"),
    "075": ("Orthogonal Safety Refusal Steering (SARSteer)", "Intervention projecting benign audio task subspaces out of refusal vectors so jailbreaks are blocked without degrading normal speech recognition.", "`Ch 16 §16.4`"),
    "076": ("Diffusion Transformer with AdaLN-Zero (DiT)", "Scalable continuous audio/AV generation backbone modulating layer norm scale/shift from time and conditions with zero-initialized residual gates.", "`Ch 36 §36.1`"),
    "077": ("Dual Classifier-Free Guidance (Dual-CFG)", "Assigns separate guidance weights to text semantics and video/reference-audio sync conditions to balance prompt fidelity against audiovisual alignment.", "`Ch 35 §35.2 / Ch 36 §36.1`"),
    "078": ("Promptable Universal Audio Separation", "General separation paradigm isolating arbitrary target sound sources from complex mixtures using text prompts, visual masks, or temporal anchor points.", "`Ch 36 §36.4`"),

    # Group 4 (#079–#092)
    "079": ("Four-Layer Commercial License Gate (L1–L4)", "Weakest-link compliance audit screening code, weights, raw audio shards, and layer-4 boundaries (`consent_proof` at data intake; `embedded_deps` in repo audits).", "`Ch 29 §29.1`"),
    "080": ("Acoustic MinHash Near-Deduplication & LSH", "Computes compact Mel-shingle fingerprints approximating Jaccard similarity and bucket-collides via LSH to deduplicate million-hour audio corpora in linear time.", "`Ch 23 §23.1`"),
    "081": ("Zero-Padding Variable-Length Sequence Packing", "Concatenates unequal-length audio–text samples into fixed context windows with block-diagonal causal masks (`cu_seqlens`) to prevent cross-sample leakage.", "`Ch 23 §23.3`"),
    "082": ("Temperature-Scaled Multi-Domain Mixing", "Reweights corpus sampling probabilities proportional to domain size raised to $1/T_{\\mathrm{mix}}$, balancing high-resource throughput against low-resource overfitting.", "`Ch 23 §23.2`"),
    "083": ("Catastrophic Forgetting & Text Replay Anchoring", "Anti-regression strategy mixing high-quality pure text back during audio training (`15–30%` for balanced SFT; `~50%` for continual pretraining or heavy-audio LoRA) to preserve base reasoning.", "`Ch 23 §23.2 / Ch 24 §24.1`"),
    "084": ("Modality-Routed Mixture of LoRA Experts (MoLoRA)", "Freezes pretrained text backbone weights and attaches separate low-rank adapter pathways for audio and cross-modal routing to prevent gradient interference.", "`Ch 24 §24.2`"),
    "085": ("Direct Preference Optimization (DPO)", "Aligns preferences directly on chosen-vs-rejected speech pairs via binary cross-entropy by eliminating the partition function using the closed-form optimal reward mapping.", "`Ch 24 §24.5`"),
    "086": ("Simple Preference Optimization (SimPO)", "Reference-free alignment objective saving reference-model VRAM by using length-normalized average log-likelihood plus a target reward margin.", "`Ch 24 §24.5`"),
    "087": ("Group Relative Policy Optimization (GRPO)", "Critic-free RL algorithm sampling a group of rollouts per prompt and estimating advantages from group-standardized relative rewards.", "`Ch 25 §25.3`"),
    "088": ("Group Sequence Policy Optimization (GSPO)", "Replaces noisy token-level importance ratios with length-normalized sequence geometric means, filtering sparse-MoE expert routing jitter.", "`Ch 25 §25.3`"),
    "089": ("Zero-Variance Advantage Collapse", "RL degeneration under binary rewards when every rollout in a group succeeds or fails identically, driving within-group std and policy gradients to zero.", "`Ch 25 §25.3`"),
    "090": ("Differentiable Reward Optimization (DiffRO)", "Relaxes discrete audio token sampling via straight-through Gumbel-Softmax so frozen multi-task discriminative reward gradients flow directly into the LM.", "`Ch 26 §26.5`"),
    "091": ("Modality-Grounded Reasoning Distillation (MGRD)", "Distillation framework requiring each reasoning step to cite verifiable acoustic timestamps and heard cues, curbing hallucination from text priors alone.", "`Ch 26 §26.2`"),
    "092": ("Dynamics-Critical Window Duplex Policy Optimization (DuplexPO)", "Activates four-factor turn-dynamics RL gradients strictly inside millisecond-level barge-in, handoff, and backchannel windows to protect semantic QA quality.", "`Ch 26 §26.4`"),

    # Group 5 (#093–#109)
    "093": ("Turn-Constructional Unit & Transition-Relevance Place (TCU/TRP)", "Minimal pragmatically complete utterance span and the natural low-friction seam at its end where speaker handoff occurs smoothly.", "`Ch 18 §18.2 / Ch 18 §18.5`"),
    "094": ("Five-State Full-Duplex FSM", "Formal control model tracking idle, listening, waiting, speaking, and dual-talk overlap states with guarded transitions to prevent deadlocks or rude cut-ins.", "`Ch 18 §18.4`"),
    "095": ("Backchanneling (BC)", "Brief listener acknowledgments ('uh-huh', 'got it') delivered during a speaker's ongoing turn to signal engagement without taking the floor.", "`Ch 18 §18.5`"),
    "096": ("Voice Activity Detection (VAD)", "Ultra-lightweight frame-level classifier detecting human speech presence versus silence or noise to emit utterance onset/offset triggers.", "`Ch 3 §3.4 / Ch 18 §18.4`"),
    "097": ("Semantic End-of-Turn Prediction (EOT)", "Combines syntactic completeness, falling pitch, and pause length to separate mid-thought breath pauses from finished questions and prevent premature cut-ins.", "`Ch 18 §18.4`"),
    "098": ("Barge-In & Immediate Yielding", "Mechanism flushing downlink playback buffers within ~100 ms when the user interrupts mid-utterance and smoothly pivoting back to listening.", "`Ch 18 §18.1 / Ch 18 §18.5`"),
    "099": ("Dual-Channel Parallel Full-Duplex Stream", "Architecture ingesting user uplink and system downlink audio streams simultaneously on a fixed frame clock to model overlapping double-talk natively.", "`Ch 19 §19.1`"),
    "100": ("Time-Division Multiplexing Full-Duplex (TDM)", "Interleaves user-listening and system-speaking micro-slots along one causal autoregressive sequence so a single-stream backbone supports full-duplex interaction.", "`Ch 19 §19.3`"),
    "101": ("Continuous-Time Markov Chain Turn-Taking Hazard (CTMC)", "Four-state infinitesimal generator rate-matrix model describing silence, single-talk, overlap, and stationary dwell distributions analytically.", "`App C §C.6`"),
    "102": ("Voice Activity Projection (VAP)", "Lookahead turn-taking model discretizing future dual-speaker activity into $2^8 = 256$ joint states to estimate marginal shift versus hold probabilities.", "`Ch 18 §18.4`"),
    "103": ("Real-Time Voice Agent", "Production interactive system closing the loop across low-latency duplex transport, speech understanding/synthesis, tool state governance, and barge-in rollback.", "`Ch 21 §21.1`"),
    "104": ("Cerebellum–Brain Dual-System Voice Agent", "Splits fast sub-second conversational reflexes and interruption control ('cerebellum') from asynchronous slow tool execution and deep planning ('brain').", "`Ch 21 §21.1 / Ch 21 §21.2`"),
    "105": ("Execution-Generation Fencing & TaskLedger", "Concurrency safety guard incrementing task generation $g_j$ on every user pivot and silently discarding late async tool replies with stale $r < g_j$.", "`Ch 21 §21.3`"),
    "106": ("Adaptive Jitter Buffer & Packet-Loss Concealment (JB/PLC)", "Transport recovery layers absorbing variable packet arrival times and smoothly extrapolating waveforms across dropped packets to prevent audio dropouts.", "`Ch 18 §18.3`"),
    "107": ("Bluetooth Hands-Free Profile Downsampling Trap (HFP)", "Hardware protocol limitation dropping Bluetooth headsets from wideband A2DP down to `8/16 kHz` narrowband mode whenever the uplink mic activates.", "`Ch 18 §18.3 / Ch 21 §21.3`"),
    "108": ("Acoustic Echo Cancellation & Echo Return Loss Enhancement (AEC/ERLE)", "Adaptively subtracts loudspeaker playback from the microphone signal using the reference feed; `ERLE` (dB) measures echo suppression depth (`>15–20 dB` target).", "`Ch 3 §3.2 / Ch 18 §18.2`"),
    "109": ("Phantom Unplayed Context Rollback", "Synchronization protocol consulting sound-card playback cursors on barge-in to trim generated-but-unheard text and audio tokens from dialogue history.", "`Ch 21 §21.3 / Ch 22 §22.3`"),

    # Group 6 (#110–#124)
    "110": ("Prefill–Decode Hardware Roofline Model", "Performance-bound model using arithmetic intensity versus ridge point $I^*$ to diagnose whether serving is compute-bound or HBM memory-bandwidth-bound.", "`Ch 22 §22.1`"),
    "111": ("Time-to-First-Audio (TTFA)", "First-packet latency from end-of-request receipt at the server to emitting the first playable audio chunk, governing perceived conversational responsiveness.", "`Ch 17 §17.4 / Ch 22 §22.1`"),
    "112": ("Inter-Chunk Audio Jitter / Time-Between-Chunks", "Variance in inter-chunk generation interval during streaming synthesis; exceeding a chunk's physical playback duration triggers client buffer underrun glitches.", "`Ch 22 §22.1`"),
    "113": ("Disaggregated Serving & SM Spatial Partitioning", "Separates heavy prefill reasoning from high-cadence vocoding across separate devices or GPU SM partitions to eliminate head-of-line tail-latency blocking.", "`Ch 22 §22.2`"),
    "114": ("Three-Subsystem Heterogeneous Mixed-Precision Quantization", "Assigns `FP16 / INT4–8 / W8A16` bit widths independently to audio encoder, language backbone, and vocoder according to second-order curvature sensitivity.", "`Ch 22 §22.4`"),
    "115": ("Activation-Weight SmoothQuant Equalization", "Exact reparameterization shifting outlier activation spikes into static weights via per-channel geometric-mean scaling to enable low-loss `W8A8` quantization.", "`App C §C.6`"),
    "116": ("Quantization Lexical Blindspot", "Evaluation blindspot under aggressive low-bit quantization where clean ASR WER looks flat while pitch contours, emotion, and speaker similarity quietly collapse.", "`Ch 22 §22.4`"),
    "117": ("MeanFlow / Consistency Few-Step Distillation", "Learns interval-averaged velocity operators to fold multi-dozen-step flow-matching ODE sampling into `1–4` real-time inference steps.", "`Ch 22 §22.4 / Ch 35 §35.2`"),
    "118": ("Attention Sink & Sliding-Window KV Eviction", "Infinite-streaming KV management keeping the first few sink anchor tokens permanently while evicting stale middle keys and re-aligning remaining RoPE phases.", "`Ch 22 §22.5`"),
    "119": ("Word Error Rate / Character Error Rate (WER/CER)", "Standard transcription error metric dividing minimum dynamic-programming edit counts (substitutions + deletions + insertions) by reference length.", "`Ch 31 §31.3`"),
    "120": ("Concatenated Minimum-Permutation WER (cpWER)", "Multi-speaker ASR metric evaluating all one-to-one predicted-to-reference speaker permutations and reporting edit distance on the optimal concatenated pairing.", "`Ch 9 §9.2 / Ch 31 §31.3`"),
    "121": ("Codec Coloration Similarity Bias (SIM-o vs. SIM-r)", "Evaluation bias where scoring cloned speaker similarity against codec-resynthesized prompts (`SIM-r`) instead of raw recordings (`SIM-o`) artificially favors shared codec artifacts.", "`Ch 31 §31.2`"),
    "122": ("Unbiased Asymptotic Fréchet Audio Distance (FAD-inf)", "Linearly extrapolates FAD along $1/n \\to 0$ to remove finite-sample covariance-trace positive bias on small evaluation sets.", "`Ch 31 §31.4 / App C §C.4`"),
    "123": ("Pause Take-Over Rate & Backchannel Resumption Rate (TOR/BAR)", "Full-duplex etiquette metrics measuring false interruptions during mid-sentence breaths (`TOR`, lower better) and smooth resumption after backchannels (`BAR`).", "`Ch 18 §18.5 / Ch 33 §33.4`"),
    "124": ("Bradley–Terry Pairwise Arena Rating", "Statistical ranking model fitting latent log-odds strengths and confidence intervals via MLE from blind pairwise win–loss comparisons.", "`Ch 31 §31.4 / App C §C.4`"),

    # Group 7 (#125–#151)
    "125": ("Interaural Time & Level Difference (ITD/ILD)", "Microsecond arrival-time lag (low frequencies) and head-shadow amplitude gap (high frequencies) between left and right ears enabling binaural localization.", "`Ch 37 §37.2`"),
    "126": ("Cone of Confusion (Front–Back Ambiguity)", "Azimuthal ambiguity under rigid-sphere or two-mic symmetry where front angle $\\theta$ and rear angle $\\pi - \\theta$ produce identical interaural time differences.", "`Ch 37 §37.2`"),
    "127": ("First-Order Ambisonics (FOA)", "Four-channel 3D spherical-harmonic format (AmbiX ACN/SN3D) pairing omnidirectional pressure $W_{\\mathrm{FOA}}$ with three orthogonal dipoles $(Y, Z, X)$.", "`Ch 37 §37.2`"),
    "128": ("Active Sound Intensity Vector & Diffuseness", "3D energy-flow direction vector derived from real-part cross-spectra of pressure and dipoles, paired with a dimensionless ratio measuring isotropic reverb vs. direct sound.", "`Ch 37 §37.2`"),
    "129": ("Sound Event Localization and Detection (SELD)", "Spatial listening task jointly identifying active sound event classes and tracking their continuous 3D azimuth and elevation trajectories in multichannel audio.", "`Ch 37 §37.2`"),
    "130": ("SE–ASR Mismatch & Observation Adding (OA)", "Remediation for aggressive single-channel denoising artifacts that hurt ASR by linearly mixing back a small fraction of the raw noisy waveform.", "`Ch 37 §37.2`"),
    "131": ("Tokenizer-Free Continuous Latent Audio LM (CALM)", "Bypasses discrete codebook bottlenecks by letting a causal backbone predict continuous acoustic latent frames autoregressively via local flow or Gaussian heads.", "`Ch 35 §35.3`"),
    "132": ("Absorbing-Mask Discrete Diffusion Audio LM (MDLM)", "Non-autoregressive LM starting from all `[MASK]` tokens and unmasking high-confidence discrete audio tokens iteratively in parallel.", "`Ch 35 §35.4`"),
    "133": ("Variance-Reduced Preference Optimization (VRPO)", "Discrete-diffusion preference alignment sharing mask timesteps across winner/loser pairs with antithetic uniforms $(u, 1-u)$ to slash gradient variance.", "`Ch 35 §35.4`"),
    "134": ("Audio Jailbreak & Acoustic Prompt Injection", "Attack vector embedding adversarial spectral perturbations, extreme prosody, or covert background speech to bypass text guardrails in omni models.", "`Ch 27 §27.1`"),
    "135": ("Detection Cost Function & Log-Likelihood-Ratio Cost (minDCF)", "Bayesian decision and proper-scoring calibration metrics weighting spoof priors against false-alarm and miss business costs.", "`Ch 28 §28.2`"),
    "136": ("Partial-Spoof Temporal Forgery Localization", "Anti-spoofing task using frame-level scores and dual-threshold hysteresis to locate exact spliced or synthetic spans inside genuine recordings.", "`Ch 28 §28.1`"),
    "137": ("Codec-Latent / Token-Intrinsic Audio Watermarking", "Embeds imperceptible cryptographic provenance signatures directly inside codec latents or token sampling so marks survive re-compression and cropping.", "`Ch 28 §28.2`"),
    "138": ("Speaker Anonymization", "Privacy transformation irreversibly suppressing and replacing biometric speaker identity while preserving linguistic content and natural prosody.", "`Ch 28 §28.2`"),
    "139": ("Audio-Visual Lip-Sync Asynchrony Window", "Asymmetric human perceptual tolerance for audio–lip misalignment (audio leading is penalized more strictly than audio lagging) and sync acceptance bounds.", "`Ch 37 §37.3`"),
    "140": ("Streaming Audio-Driven Talking Avatar", "Real-time system driving 3D Gaussian or diffusion facial lip motion, head pose, and listening micro-expressions from live speech within ~100 ms lookahead.", "`Ch 37 §37.3`"),
    "141": ("Multi-Clock Drift Compensation & Resampling", "Adaptive phase-locked sliding window and fractional resampling correcting long-term drift between audio crystal oscillators, camera frame clocks, and network clocks.", "`Ch 2 §2.2 / Ch 37 §37.3`"),
    "142": ("Voice-Driven GUI & Software Engineering Agent", "Agent grounding spoken references in screen vision, browser DOM trees, or terminal tools with mandatory spoken confirmation gates for destructive writes.", "`Ch 37 §37.4`"),
    "143": ("Embodied Audio-Vision-Language-Action Policy (Audio-VLA)", "Multimodal robotics policy fusing contact impacts, friction textures, and vision to overcome visual occlusion during fine force-controlled manipulation.", "`Ch 37 §37.4`"),
    "144": ("Vowel Space Area (VSA)", "Area of the triangle spanned by corner vowels `/a/, /i/, /u/` in the $(F_1, F_2)$ formant plane, quantifying articulatory collapse in dysarthria.", "`Web Ext §1`"),
    "145": ("Clinical Acoustic Hardware Confounding Shortcut", "Statistical failure where clinical audio models latch onto clinic microphone response or room noise instead of pathology, collapsing on external hospital validation.", "`Ch 31 §31.4 / Web Ext §1`"),
    "146": ("Intracortical / ECoG Speech Neuroprosthesis", "Brain–computer interface decoding motor-cortex microelectrode or ECoG signals in real time to restore phoneme text and personalized speech for anarthria patients.", "`Web Ext §2`"),
    "147": ("Passive Acoustic Monitoring & Anomalous Sound Detection (PAM/ASD)", "Applies self-supervised audio foundation models to wildlife field recordings and industrial rotating-machine noise for zero-shot species surveys and early fault alerts.", "`Web Ext §3–§4`"),
    "148": ("Global Notation & Tensor Axis Bridge (N1–N9)", "Monograph-wide symbol contract separating sample, STFT, token, and continuous flow-time indices while bridging tensor memory layouts across open-source repos.", "`App A §A.1`"),
    "149": ("On-Call Production Symptom Triage Playbook", "Diagnostic guide tracing live failure symptoms (TTFA timeouts, phase clicks, tone flips, crosstalk) back to minimal mathematical root causes and fixes.", "`App B §B.3`"),
    "150": ("Pollaczek–Khinchine M/G/1 Queueing Waiting Law", "Queueing theorem proving streaming wait time scales linearly with service-time variance, showing why eliminating kernel jitter can halve tail latency.", "`App C §C.6`"),
    "151": ("Hessian-Trace KKT Optimal Bit-Allocation Law", "Mixed-precision theorem proving optimal inter-subsystem bit-width differences scale logarithmically with Hessian-trace curvature sensitivity under second-order loss.", "`App C §C.6`"),
}


EN_EXTRA_ACRONYMS: dict[str, str] = {
    "079": "L1–L4",
    "122": "FAD-inf",
    "124": "Bradley–Terry",
}


def _english_group_for_id(idx: int) -> tuple[int, str]:
    for g_no, (anchor, _heading, _span, start, end) in enumerate(EN_GROUPS, 1):
        if start <= idx <= end:
            return g_no, anchor
    raise ValueError(f"Term index out of range: {idx}")


def _extract_english_az_rows() -> list[tuple[str, str, str, str, int, str]]:
    """Build deterministic A–Z acronym rows from EN_ENTRIES."""
    rows: list[tuple[str, str, str, str, int, str]] = []
    for idx in range(1, 152):
        key = f"{idx:03d}"
        term, _defn, ch = EN_ENTRIES[key]
        acro = EN_EXTRA_ACRONYMS.get(key)
        base_term = term
        m = re.search(r"\(([^()]+)\)\s*$", term)
        if m:
            cand = m.group(1).strip()
            if acro is None and len(cand) <= 18 and "Temporal + Depth" not in cand and "Front–Back" not in cand:
                acro = cand
            if acro == cand:
                base_term = term[: m.start()].strip()
        if not acro:
            continue
        if acro == "SIM-o vs. SIM-r":
            acro = "SIM-o / SIM-r"
        g_no, g_anchor = _english_group_for_id(idx)
        rows.append((acro, key, base_term, ch, g_no, g_anchor))
    rows.sort(key=lambda r: (r[0].replace("–", "-").lower(), r[1]))
    return rows


def render_english_section(
    app_a_file: str | None = None,
    app_a_sec: str | None = None,
    chapter_count: int | None = None,
    cutoff_date: str | None = None,
    *,
    root: Path = ROOT,
) -> str:
    if app_a_file is None or app_a_sec is None or chapter_count is None:
        resolved_file, resolved_sec, resolved_count = _appendix_a_spec(root)
        app_a_file = app_a_file or resolved_file
        app_a_sec = app_a_sec or resolved_sec
        chapter_count = chapter_count if chapter_count is not None else resolved_count
    cutoff = cutoff_date or _edition_cutoff(root)
    use_v3 = _is_v3_appendix_a(root, app_a_file=app_a_file, sec_prefix=app_a_sec)
    app_a_ref = (
        f"[Appendix A (§A.1–§A.6)](../chapters_en/{app_a_file}#sec-{app_a_sec}-6)"
        if use_v3
        else f"[Appendix A §{app_a_sec}.3](../chapters_en/{app_a_file}#sec-{app_a_sec}-3)"
    )
    total_terms = len(EN_ENTRIES)
    last_id = f"{total_terms:03d}"
    az_rows = _extract_english_az_rows()
    scope_phrase = (
        f"all nine volumes ({chapter_count} chapters and appendices)"
        if use_v3
        else f"all {chapter_count} chapters and appendices"
    )
    group_nav_links = ", ".join(
        f"[Group {g_no}](#{anchor}) (`#{start:03d}–#{end:03d}`, {span})"
        for g_no, (anchor, _heading, span, start, end) in enumerate(EN_GROUPS[:-1], 1)
    )
    last_anchor, _last_heading, last_span, last_start, last_end = EN_GROUPS[-1]
    group_nav_links += (
        f", and [Group {len(EN_GROUPS)}](#{last_anchor}) "
        f"(`#{last_start:03d}–#{last_end:03d}`, {last_span})"
    )
    lines: list[str] = [
        "## English",
        "",
        f"This bilingual glossary catalogs **{total_terms} core technical terms** across {scope_phrase} of *Omni & Speech Language Model Tutorial* (cutoff `{cutoff}`). Chinese rows use `` `001`–`{last_id}` `` above; English rows below use `` `#001`–`#{last_id}` `` so cross-references distinguish the two tables unambiguously.",
        "",
        f"Jump to the [English A–Z acronym index](#en-az-index) (or the [Chinese A–Z index](#az-index)) or browse the seven English thematic groups: {group_nav_links}.",
        "",
        f"For plain-language intuition cards, the nine global notation disambiguation rules (`N1–N9`), and cross-repository tensor axis conversion tables, see {app_a_ref}.",
        "",
        '<a id="en-az-index"></a>',
        "",
        "### English Acronym A–Z Quick Index",
        "",
        "| Acronym | Canonical English Term (`#ID`) | Canonical Ch. | Thematic Group |",
        "|---|---|---|---|",
    ]
    for acro, key, base_term, ch, g_no, g_anchor in az_rows:
        lines.append(f"| **`{acro}`** | {base_term} (`#{key}`) | {ch} | [Group {g_no}](#{g_anchor}) |")
    lines.append("")

    for anchor, heading, _span, start, end in EN_GROUPS:
        lines.extend([
            f'<a id="{anchor}"></a>',
            "",
            f"### {heading}",
            "",
            "| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |",
            "|---:|---|---|---|",
        ])
        for idx in range(start, end + 1):
            key = f"{idx:03d}"
            term, definition, ch = EN_ENTRIES[key]
            lines.append(f"| `#{key}` | **{term}** | {definition} | {ch} |")
        lines.append("")
    return "\n".join(lines)


def _split_md_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", body)]


def build_glossary_text(orig: str, *, root: Path = ROOT, stage: str | None = None) -> str:
    active_stage = stage or _get_workflow_stage(root)
    app_a_file, app_a_sec, chapter_count = _appendix_a_spec(root)
    cutoff = _edition_cutoff(root)
    updated = orig
    for row_id, replacement in (("020", ZH_020_NEW), ("083", ZH_083_NEW)):
        row_re = re.compile(rf"^\|\s*`{row_id}`\s*\|.*$", re.M)
        if not row_re.search(updated):
            raise ValueError(f"Could not locate ZH row `{row_id}` in docs/glossary.md")
        updated = row_re.sub(lambda _m, rep=replacement: rep, updated, count=1)

    if active_stage == "zh_rewrite":
        return updated

    en_match = re.search(r"(?m)^##\s+English\s*$", updated)
    if not en_match:
        raise ValueError("Missing '## English' heading in docs/glossary.md")
    updated = updated[:en_match.start()] + render_english_section(
        app_a_file, app_a_sec, chapter_count, cutoff_date=cutoff, root=root
    )
    return updated


def _extract_sec20_3_match(
    text: str,
    *,
    sec_prefix: str = "21",
    v3_mode: bool | None = None,
) -> re.Match[str] | None:
    use_v3 = (sec_prefix in _V3_PLUS_APPENDIX_A_PREFIXES) if v3_mode is None else bool(v3_mode)
    if use_v3:
        m = re.search(
            rf'(<a (?:id|name)="sec-{re.escape(sec_prefix)}-6"></a>)(.*?)(<a (?:id|name)="sec-{re.escape(sec_prefix)}-7"></a>|\Z)',
            text,
            re.S,
        )
        if m:
            return m
    return re.search(
        rf'(<a (?:name|id)="sec-{re.escape(sec_prefix)}-3"></a>)(.*?)(<a (?:name|id)="sec-{re.escape(sec_prefix)}-4"></a>)',
        text,
        re.S,
    )


def _extract_markdown_tables(text: str) -> list[list[list[str]]]:
    """Parse contiguous Markdown pipe tables into lists of rows (excluding separator rows)."""
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("|"):
            if re.match(r"^\|[\s:\-\|]+\|$", ln):
                continue
            cur.append(_split_md_row(ln))
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def _norm_en_words(text: str) -> set[str]:
    cleaned = text.replace("`", "").replace("–", "-").replace("—", "-").lower()
    stop = {"and", "vs", "the", "of", "for", "with", "in", "a", "an", "to"}
    return {w for w in re.split(r"[^a-z0-9]+", cleaned) if w and w not in stop}


def _extract_chapter_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for m in re.finditer(r"Ch\s*(\d+)", text):
        nums.add(m.group(1))
    for m in re.finditer(r"Ch\s*\d+(?:\s*§[\d.]+)?((?:\s*,\s*\d+)+)", text):
        for n in re.findall(r"\d+", m.group(1)):
            nums.add(n)
    return nums


def _extract_group_nav_counts(sec_body: str) -> list[int] | None:
    """Extract the 7-group entry counts from a glossary group navigation table."""
    for tbl in _extract_markdown_tables(sec_body):
        if len(tbl) < 2 or len(tbl[0]) != 4:
            continue
        data_rows = tbl[1:]
        if all(("#group-" in r[0] or "#en-group-" in r[0]) for r in data_rows):
            counts: list[int] = []
            for r in data_rows:
                m = re.search(r"\d+", r[3])
                if not m:
                    return None
                counts.append(int(m.group(0)))
            return counts
    return None


def _sync_group_nav_table(sec_body: str, group_counts: list[int]) -> str:
    """Refresh 7-group counts in Appendix A §21.3 nav table from docs/glossary.md SSOT."""
    if len(group_counts) != 7:
        return sec_body
    out_lines: list[str] = []
    for ln in sec_body.splitlines(keepends=True):
        m = re.search(r"#(?:en-)?group-([1-7])\)", ln)
        if m and ln.lstrip().startswith("|"):
            g_idx = int(m.group(1)) - 1
            expected_count = group_counts[g_idx]
            ln = re.sub(
                r"\|[ \t]*`?\d+`?[ \t]*\|[ \t]*(\r?\n?)$",
                lambda hit, cnt=expected_count: f"| `{cnt}` |{hit.group(1)}",
                ln,
                count=1,
            )
        out_lines.append(ln)
    return "".join(out_lines)


def patch_ch20_sec20_3(
    orig: str,
    replacements: list[tuple[str, str]],
    label: str,
    *,
    sec_prefix: str = "21",
    group_counts: list[int] | None = None,
    allow_top25: bool = False,
    v3_mode: bool | None = None,
) -> str:
    use_v3 = (sec_prefix in _V3_PLUS_APPENDIX_A_PREFIXES) if v3_mode is None else bool(v3_mode)
    sec_match = _extract_sec20_3_match(orig, sec_prefix=sec_prefix, v3_mode=use_v3)
    if not sec_match:
        boundary = f"§A.6 (<a id=\"sec-{sec_prefix}-6\"></a>)" if use_v3 else f"§{sec_prefix}.3..§{sec_prefix}.4"
        raise ValueError(f"Could not locate {boundary} boundaries in {label}")
    sec_body = sec_match.group(2)
    if group_counts is not None:
        sec_body = _sync_group_nav_table(sec_body, group_counts)
    is_top25 = (allow_top25 or use_v3) and not re.search(r"(?m)^####\s+", sec_body)
    for old, new in replacements:
        if new in sec_body:
            continue
        if old in sec_body:
            sec_body = sec_body.replace(old, new, 1)
            continue
        if is_top25:
            # In Plan A Top-25 / v3 §A.6 concise mode, never force-inject legacy 105-row lines.
            continue
        raise ValueError(f"Expected §{sec_prefix}.3 row not found in {label}: {old[:80]!r}")
    return orig[:sec_match.start(2)] + sec_body + orig[sec_match.end(2):]


def _parse_sec20_3_tables(text: str, *, sec_prefix: str = "21") -> tuple[list[int], list[list[str]]] | None:
    m = _extract_sec20_3_match(text, sec_prefix=sec_prefix)
    if not m:
        return None
    parts = re.split(r"(?=^#### )", m.group(2), flags=re.M)[1:]
    group_counts: list[int] = []
    all_rows: list[list[str]] = []
    for part in parts:
        rows = [
            _split_md_row(ln)
            for ln in part.splitlines()
            if ln.startswith("|")
            and not ln.startswith("|---")
            and not ln.startswith("| 中文")
            and not ln.startswith("| Canonical")
        ]
        group_counts.append(len(rows))
        all_rows.extend(rows)
    return group_counts, all_rows


def _parse_top25_table(sec_body: str, *, expect_cols: int) -> list[list[str]] | None:
    """Locate and return data rows of the single Top-25 quick-reference table in §21.3."""
    for tbl in _extract_markdown_tables(sec_body):
        if len(tbl) >= 2 and len(tbl[0]) == expect_cols:
            return tbl[1:]
    return None


def _parse_glossary_groups(section_text: str, anchor_prefix: str, row_re: re.Pattern[str]) -> tuple[list[int], list[str]]:
    """Verify all 7 group anchors exist and count valid entries inside each group."""
    errors: list[str] = []
    positions: list[tuple[int, int]] = []
    for g_no in range(1, 8):
        anchor = f'<a id="{anchor_prefix}{g_no}"></a>'
        pos = section_text.find(anchor)
        if pos < 0:
            errors.append(f"docs/glossary.md missing group anchor: {anchor}")
        else:
            positions.append((g_no, pos))
    if len(positions) != 7:
        return [], errors
    positions.sort(key=lambda item: item[1])
    counts: list[int] = []
    for idx, (_g_no, start) in enumerate(positions):
        end = positions[idx + 1][1] if idx + 1 < len(positions) else len(section_text)
        chunk = section_text[start:end]
        counts.append(sum(1 for ln in chunk.splitlines() if row_re.match(ln)))
    return counts, errors


def _validate_glossary_ssot(
    glossary_text: str,
    *,
    stage: str = "bilingual_release",
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], list[int], list[str]]:
    """Validate docs/glossary.md as the sole >=151-term contiguous bilingual SSOT."""
    errors: list[str] = []
    zh_entries: dict[str, dict[str, str]] = {}
    en_entries: dict[str, dict[str, str]] = {}

    if not _is_contiguous_term_ids(sorted(EN_ENTRIES.keys())):
        errors.append(
            f"EN_ENTRIES keys must be contiguous 001..N (N >= {MIN_GLOSSARY_TERMS}): got {len(EN_ENTRIES)} entries"
        )

    en_match = re.search(r"(?m)^##\s+English\s*$", glossary_text)
    if not en_match:
        errors.append("Missing '## English' heading in docs/glossary.md")
        zh_sec = glossary_text
        en_sec = ""
    else:
        zh_sec = glossary_text[:en_match.start()]
        en_sec = glossary_text[en_match.start():]

    # 1. ZH groups, nav table, A-Z index, and full contiguous (>=151) table validation
    if '<a id="az-index"></a>' not in zh_sec:
        errors.append("docs/glossary.md missing ZH A-Z index anchor '<a id=\"az-index\"></a>'")
    zh_group_counts, zh_group_errs = _parse_glossary_groups(
        zh_sec, "group-", re.compile(r"^\|\s*`\d{3}`\s*\|")
    )
    errors.extend(zh_group_errs)

    # Validate all Markdown tables in ZH section have no empty cells
    for tbl_idx, tbl in enumerate(_extract_markdown_tables(zh_sec), 1):
        width = len(tbl[0])
        for row_idx, row in enumerate(tbl[1:], 1):
            if len(row) != width or any(not c for c in row):
                errors.append(
                    f"docs/glossary.md ZH table {tbl_idx} row {row_idx} malformed or has empty cell: {row!r}"
                )

    zh_row_lines = [ln for ln in zh_sec.splitlines() if re.match(r"^\|\s*`\d{3}`\s*\|", ln)]
    zh_nums = [re.match(r"^\|\s*`(\d{3})`\s*\|", ln).group(1) for ln in zh_row_lines]
    if not _is_contiguous_term_ids(zh_nums):
        errors.append(
            f"docs/glossary.md ZH row IDs must be contiguous 001..N (N >= {MIN_GLOSSARY_TERMS}): count={len(zh_nums)}"
        )
    if zh_group_counts:
        if any(c <= 0 for c in zh_group_counts) or sum(zh_group_counts) != len(zh_nums):
            errors.append(
                f"docs/glossary.md ZH group counts invalid: {zh_group_counts} (sum={sum(zh_group_counts)} vs rows={len(zh_nums)})"
            )
        zh_nav_counts = _extract_group_nav_counts(zh_sec)
        if zh_nav_counts != zh_group_counts:
            errors.append(
                f"docs/glossary.md ZH top navigation counts mismatch: {zh_nav_counts} != {zh_group_counts}"
            )
    for ln in zh_row_lines:
        cells = _split_md_row(ln)
        if len(cells) != 5 or any(not c for c in cells):
            errors.append(f"docs/glossary.md malformed 5-col ZH row: {ln[:80]!r}")
            continue
        row_id = cells[0].strip("`")
        zh_term, zh_en_term, zh_def, zh_ch = cells[1], cells[2], cells[3], cells[4]
        if not (zh_term.startswith("**") and zh_term.endswith("**") and len(zh_term) > 4):
            errors.append(f"docs/glossary.md ZH #{row_id} term must be bolded: {zh_term!r}")
        if row_id in EN_ENTRIES:
            exp_term, _exp_def, exp_ch = EN_ENTRIES[row_id]
            if zh_en_term != exp_term:
                errors.append(
                    f"docs/glossary.md ZH #{row_id} English term drift: {zh_en_term!r} != {exp_term!r}"
                )
            if zh_ch != exp_ch:
                errors.append(
                    f"docs/glossary.md ZH #{row_id} canonical chapter drift: {zh_ch!r} != {exp_ch!r}"
                )
        if row_id == "020" and "$D_{\\mathrm{hop}}$" not in zh_def:
            errors.append("docs/glossary.md ZH #020 must use $D_{\\mathrm{hop}}$ (Appendix A rule N7)")
        if row_id == "083" and ("15%～30%" not in zh_def or "50%" not in zh_def):
            errors.append("docs/glossary.md ZH #083 missing two-tier text replay ratio")
        zh_entries[row_id] = {
            "zh_term": zh_term.strip("*").strip(),
            "en_term": zh_en_term,
            "definition": zh_def,
            "chapter": zh_ch,
        }

    # 2. Full contiguous (>=151) EN table validation & zero-CJK/fullwidth check
    if en_sec:
        if '<a id="en-az-index"></a>' not in en_sec:
            errors.append("docs/glossary.md missing EN A-Z index anchor '<a id=\"en-az-index\"></a>'")
        en_group_counts, en_group_errs = _parse_glossary_groups(
            en_sec, "en-group-", re.compile(r"^\|\s*`#\d{3}`\s*\|")
        )
        errors.extend(en_group_errs)

        en_row_lines = [ln for ln in en_sec.splitlines() if re.match(r"^\|\s*`#\d{3}`\s*\|", ln)]
        en_nums = [re.match(r"^\|\s*`#(\d{3})`\s*\|", ln).group(1) for ln in en_row_lines]
        if not _is_contiguous_term_ids(en_nums):
            errors.append(
                f"docs/glossary.md EN row IDs must be contiguous 001..N (N >= {MIN_GLOSSARY_TERMS}): count={len(en_nums)}"
            )
        elif stage != "zh_rewrite" and en_nums != zh_nums:
            errors.append(
                f"docs/glossary.md EN/ZH row ID count mismatch: EN={len(en_nums)} vs ZH={len(zh_nums)}"
            )
        if en_group_counts:
            if any(c <= 0 for c in en_group_counts) or sum(en_group_counts) != len(en_nums):
                errors.append(
                    f"docs/glossary.md EN group counts invalid: {en_group_counts} (sum={sum(en_group_counts)} vs rows={len(en_nums)})"
                )
            elif stage != "zh_rewrite" and zh_group_counts and en_group_counts != zh_group_counts:
                errors.append(
                    f"docs/glossary.md EN group counts mismatch ZH: EN={en_group_counts} != ZH={zh_group_counts}"
                )
        for ln in en_row_lines:
            cells = _split_md_row(ln)
            if len(cells) != 4 or any(not c for c in cells):
                errors.append(f"docs/glossary.md malformed 4-col EN row: {ln[:80]!r}")
                continue
            row_id = cells[0].strip("`#").zfill(3)
            if row_id in EN_ENTRIES:
                exp_term, exp_def, exp_ch = EN_ENTRIES[row_id]
                if cells[1] != f"**{exp_term}**" or cells[2] != exp_def or cells[3] != exp_ch:
                    errors.append(f"docs/glossary.md EN #{row_id} content drifts from EN_ENTRIES SSOT")
            en_entries[row_id] = {
                "en_term": cells[1].strip("*").strip(),
                "definition": cells[2],
                "chapter": cells[3],
            }
        cjk_hits = CJK_FULLWIDTH_RE.findall(en_sec)
        if cjk_hits:
            errors.append(
                f"Found {len(cjk_hits)} CJK/fullwidth chars inside ## English: {''.join(cjk_hits[:12])!r}"
            )
        for anchor, *_ in EN_GROUPS:
            if f'<a id="{anchor}"></a>' not in en_sec:
                errors.append(f"Missing EN group anchor: {anchor}")

    if "15–30%" not in EN_ENTRIES["083"][1] or "~50%" not in EN_ENTRIES["083"][1]:
        errors.append("docs/glossary.md EN #083 missing two-tier text replay ratio")

    return zh_entries, en_entries, zh_group_counts, errors


def _validate_glossary_ssot_json(
    root: Path,
    zh_entries: dict[str, dict[str, str]],
    en_entries: dict[str, dict[str, str]],
) -> list[str]:
    """Verify schema/glossary_ssot.json (when present) aligns 1:1 with docs/glossary.md."""
    errors: list[str] = []
    ssot_path = root / "schema" / "glossary_ssot.json"
    if not ssot_path.is_file():
        return errors
    try:
        data = json.loads(ssot_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"schema/glossary_ssot.json invalid JSON: {exc}"]
    terms = data.get("terms")
    if not isinstance(terms, list):
        return ["schema/glossary_ssot.json missing 'terms' list"]

    seen_ids: list[str] = []
    seen_set: set[str] = set()
    for raw_item in terms:
        if not isinstance(raw_item, dict):
            errors.append("schema/glossary_ssot.json contains non-object term entry")
            continue
        item = normalize_glossary_term_record(raw_item)
        tid = str(item.get("id") or "").strip().zfill(3)
        if tid in seen_set:
            errors.append(f"schema/glossary_ssot.json duplicate term id #{tid}")
        seen_set.add(tid)
        seen_ids.append(tid)
        if tid in zh_entries:
            if item.get("term_zh") != zh_entries[tid]["zh_term"]:
                errors.append(
                    f"schema/glossary_ssot.json #{tid} term_zh drift: "
                    f"{item.get('term_zh')!r} != {zh_entries[tid]['zh_term']!r}"
                )
        if tid in en_entries:
            if item.get("term_en") != en_entries[tid]["en_term"]:
                errors.append(
                    f"schema/glossary_ssot.json #{tid} term_en drift: "
                    f"{item.get('term_en')!r} != {en_entries[tid]['en_term']!r}"
                )
        plain_zh = item.get("plain_zh")
        if not isinstance(plain_zh, str) or not plain_zh.strip():
            errors.append(f"schema/glossary_ssot.json #{tid} missing non-empty plain_zh")
        elif "$" in plain_zh:
            errors.append(f"schema/glossary_ssot.json #{tid} plain_zh must be formula-free (found '$')")
        plain_en = item.get("plain_en")
        if not isinstance(plain_en, str) or not plain_en.strip():
            errors.append(f"schema/glossary_ssot.json #{tid} missing non-empty plain_en")
        elif "$" in plain_en:
            errors.append(f"schema/glossary_ssot.json #{tid} plain_en must be formula-free (found '$')")
        if "volume" in item and item["volume"] is not None:
            if not isinstance(item["volume"], str) or not item["volume"].strip():
                errors.append(f"schema/glossary_ssot.json #{tid} optional 'volume' must be a non-empty string")
        if "top18_rank" in item and item["top18_rank"] is not None:
            rank = item["top18_rank"]
            if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or rank > 18:
                errors.append(f"schema/glossary_ssot.json #{tid} optional 'top18_rank' must be int in 1..18")

    if not _is_contiguous_term_ids(sorted(seen_ids)):
        errors.append(
            f"schema/glossary_ssot.json term IDs must be contiguous 001..N (N >= {MIN_GLOSSARY_TERMS}): count={len(seen_ids)}"
        )
    elif zh_entries and seen_set != set(zh_entries.keys()):
        errors.append(
            f"schema/glossary_ssot.json term IDs mismatch docs/glossary.md: "
            f"json={len(seen_set)} vs md={len(zh_entries)}"
        )
    return errors


def _validate_appendix_a_zh_top25(
    ch20_zh: str,
    zh_entries: dict[str, dict[str, str]],
    en_entries: dict[str, dict[str, str]],
    glossary_group_counts: list[int],
    *,
    sec_prefix: str = "21",
    v3_mode: bool | None = None,
) -> list[str]:
    """Validate Appendix A ZH glossary section (§A.6 in v3.0/v4.0, or §21.3 concise/Top-25 in v2.x)."""
    errors: list[str] = []
    use_v3 = (sec_prefix in _V3_PLUS_APPENDIX_A_PREFIXES) if v3_mode is None else bool(v3_mode)
    sec_label = "§A.6" if use_v3 else f"§{sec_prefix}.3"
    m = _extract_sec20_3_match(ch20_zh, sec_prefix=sec_prefix, v3_mode=use_v3)
    if not m:
        boundary = f"§A.6 (<a id=\"sec-{sec_prefix}-6\"></a>)" if use_v3 else f"§{sec_prefix}.3..§{sec_prefix}.4"
        return [f"Could not locate {boundary} boundaries in Appendix A ZH"]

    sec_body = m.group(2)

    # 1. Required single-source entry links
    if "../docs/glossary.md" not in sec_body:
        errors.append(f"Appendix A ZH {sec_label} missing entry link to '../docs/glossary.md'")
    if "../site/glossary.html" not in sec_body:
        errors.append(f"Appendix A ZH {sec_label} missing entry link to '../site/glossary.html'")

    # 2. Never re-inflated with legacy #### sub-groups
    if re.search(r"(?m)^####\s+", sec_body):
        errors.append(
            f"Appendix A ZH {sec_label} must stay concise without legacy '####' sub-groups"
        )

    tables = _extract_markdown_tables(sec_body)
    nav_counts = _extract_group_nav_counts(sec_body)
    top25_rows = _parse_top25_table(sec_body, expect_cols=5)

    # 2.0 / v3.0 concise pocket single-source entry mode (no inline Top-25 table)
    if top25_rows is None and not tables:
        if not use_v3:
            term_count_str = str(max(len(zh_entries), MIN_GLOSSARY_TERMS))
            if term_count_str not in sec_body and str(MIN_GLOSSARY_TERMS) not in sec_body:
                errors.append(
                    f"Appendix A ZH {sec_label} concise entry missing '{term_count_str}' canonical term count"
                )
        if nav_counts is not None and glossary_group_counts and nav_counts != glossary_group_counts:
            errors.append(
                f"Appendix A ZH {sec_label} 7-group nav counts drift from docs/glossary.md: "
                f"{nav_counts} != {glossary_group_counts}"
            )
        return errors

    if "../docs/glossary.md#az-index" not in sec_body:
        errors.append(f"Appendix A ZH §{sec_prefix}.3 missing A-Z index link '../docs/glossary.md#az-index'")
    for g_no in range(1, 8):
        link = f"../docs/glossary.md#group-{g_no}"
        if link not in sec_body:
            errors.append(f"Appendix A ZH §{sec_prefix}.3 missing group link '{link}'")

    if nav_counts != glossary_group_counts:
        errors.append(
            f"Appendix A ZH §{sec_prefix}.3 7-group nav counts drift from docs/glossary.md: "
            f"{nav_counts} != {glossary_group_counts}"
        )

    if top25_rows is None:
        errors.append(f"Appendix A ZH §{sec_prefix}.3 missing 5-column Top-25 quick-reference table")
        return errors

    if len(top25_rows) != EXPECTED_TOP25_COUNT:
        errors.append(
            f"Appendix A ZH §{sec_prefix}.3 Top-25 row count mismatch: got {len(top25_rows)}, "
            f"expected {EXPECTED_TOP25_COUNT}"
        )
        return errors

    # 3. Row-by-row SSOT binding & anchor parity against docs/glossary.md
    for idx, (row, spec) in enumerate(zip(top25_rows, APPENDIX_A_TOP25_SPECS), 1):
        if len(row) != 5 or any(not c for c in row):
            errors.append(f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} malformed (expected 5 non-empty cols)")
            continue
        zh_term, en_term, zh_def, abbrev, ch_ref = row
        exp_zh_term = str(spec["zh_term"])
        glossary_ids = tuple(spec["glossary_ids"])  # type: ignore[arg-type]
        exp_abbrev = str(spec["abbrev"])
        top25_anchors = tuple(spec["top25_def_anchors"])  # type: ignore[arg-type]
        glossary_zh_anchors = dict(spec["glossary_zh_anchors"])  # type: ignore[arg-type]

        if zh_term != exp_zh_term:
            errors.append(
                f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} Chinese term drift: {zh_term!r} != {exp_zh_term!r}"
            )
        if abbrev != exp_abbrev:
            errors.append(
                f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) abbrev drift: {abbrev!r} != {exp_abbrev!r}"
            )

        # Verify every bound SSOT ID exists in docs/glossary.md ZH & EN
        ssot_en_words: set[str] = set()
        needed_chapters: set[str] = set()
        row_en_words = _norm_en_words(en_term)
        if not row_en_words:
            errors.append(f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) has empty English term")

        for gid in glossary_ids:
            if gid not in zh_entries or gid not in en_entries:
                errors.append(
                    f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) references missing docs/glossary.md #{gid}"
                )
                continue
            g_zh = zh_entries[gid]
            g_words = _norm_en_words(g_zh["en_term"])
            ssot_en_words |= g_words
            if row_en_words and not (row_en_words & g_words):
                errors.append(
                    f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) English term {en_term!r} "
                    f"does not match docs/glossary.md #{gid} ({g_zh['en_term']!r})"
                )
            # Primary chapter in docs/glossary.md must be covered by Appendix A Top-25 chapter column
            g_chs = re.findall(r"Ch\s*(\d+)", g_zh["chapter"])
            if g_chs:
                needed_chapters.add(g_chs[0])
            # Verify docs/glossary.md ZH definition retains all key semantic/numeric anchors
            for g_anchor in glossary_zh_anchors.get(gid, ()):
                if g_anchor not in g_zh["definition"]:
                    errors.append(
                        f"docs/glossary.md ZH #{gid} definition anchor drift (missing {g_anchor!r}) "
                        f"linked to Appendix A §{sec_prefix}.3 Top-25 row {idx} ({zh_term})"
                    )

        extra_en_words = row_en_words - ssot_en_words
        if extra_en_words:
            errors.append(
                f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) English term {en_term!r} "
                f"drifts from docs/glossary.md {glossary_ids}: unexpected word(s) {sorted(extra_en_words)}"
            )

        row_chapters = _extract_chapter_numbers(ch_ref)
        missing_chapters = needed_chapters - row_chapters
        if missing_chapters:
            errors.append(
                f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) chapter ref {ch_ref!r} "
                f"missing docs/glossary.md primary chapter(s) {sorted(missing_chapters)}"
            )

        for raw_anchor in top25_anchors:
            anchor = raw_anchor.replace("{sec}", sec_prefix)
            if anchor not in zh_def:
                errors.append(
                    f"Appendix A ZH §{sec_prefix}.3 Top-25 row {idx} ({zh_term}) definition/numeric anchor drift: "
                    f"missing {anchor!r}"
                )

    return errors


def _validate_appendix_a_en_sec21_3(
    ch20_en: str,
    en_entries: dict[str, dict[str, str]],
    glossary_group_counts: list[int],
    *,
    sec_prefix: str = "21",
    v3_mode: bool | None = None,
) -> list[str]:
    """Validate Appendix A EN glossary section (§A.6 in v3.0/v4.0, or §21.3 in v2.x)."""
    errors: list[str] = []
    use_v3 = (sec_prefix in _V3_PLUS_APPENDIX_A_PREFIXES) if v3_mode is None else bool(v3_mode)
    sec_label = "§A.6" if use_v3 else f"§{sec_prefix}.3"
    m = _extract_sec20_3_match(ch20_en, sec_prefix=sec_prefix, v3_mode=use_v3)
    if not m:
        boundary = f"§A.6 (<a id=\"sec-{sec_prefix}-6\"></a>)" if use_v3 else f"§{sec_prefix}.3..§{sec_prefix}.4"
        return [f"Could not locate {boundary} boundaries in Appendix A EN"]

    sec_body = m.group(2)
    if "../docs/glossary.md#english" not in sec_body:
        errors.append(f"Appendix A EN {sec_label} missing entry link to '../docs/glossary.md#english'")

    if cjk_sec := CJK_FULLWIDTH_RE.findall(sec_body):
        errors.append(
            f"Appendix A EN {sec_label} contains CJK/fullwidth chars: {''.join(cjk_sec[:12])!r}"
        )

    tables = _extract_markdown_tables(sec_body)
    nav_counts = _extract_group_nav_counts(sec_body)
    has_subgroups = bool(re.search(r"(?m)^####\s+", sec_body))

    # 2.0 / v3.0 concise pocket single-source entry mode (no inline tables)
    if not has_subgroups and not tables:
        if "../site_en/glossary.html" not in sec_body:
            errors.append(f"Appendix A EN {sec_label} concise entry missing link to '../site_en/glossary.html'")
        if not use_v3:
            term_count_str = str(max(len(en_entries), MIN_GLOSSARY_TERMS))
            if term_count_str not in sec_body and str(MIN_GLOSSARY_TERMS) not in sec_body:
                errors.append(
                    f"Appendix A EN {sec_label} concise entry missing '{term_count_str}' canonical term count"
                )
        return errors

    if glossary_group_counts and nav_counts != glossary_group_counts:
        errors.append(
            f"Appendix A EN §{sec_prefix}.3 7-group nav counts drift from docs/glossary.md: "
            f"{nav_counts} != {glossary_group_counts}"
        )
    if has_subgroups:
        en_parsed = _parse_sec20_3_tables(ch20_en, sec_prefix=sec_prefix)
        if en_parsed is None:
            errors.append(f"Could not parse §{sec_prefix}.3 grouped tables in Appendix A EN")
            return errors
        en_groups, en_rows = en_parsed
        if not en_groups or any(c <= 0 for c in en_groups):
            errors.append(
                f"Appendix A EN §{sec_prefix}.3 group row counts invalid (expected non-empty groups): EN={en_groups}"
            )
        found_replay_row = False
        for idx, ce in enumerate(en_rows, 1):
            if len(ce) != 4 or any(not c for c in ce):
                errors.append(f"Appendix A EN §{sec_prefix}.3 row {idx} malformed (expected 4 non-empty cols)")
                continue
            if ce[0] == "Catastrophic Forgetting & Text Replay":
                found_replay_row = True
                if "15–30%" not in ce[1] or "~50%" not in ce[1] or f"#sec-{sec_prefix}-1-3" not in ce[1]:
                    errors.append(
                        f"Appendix A EN §{sec_prefix}.3 Catastrophic Forgetting row missing two-tier ratio or #sec-{sec_prefix}-1-3"
                    )
        if not found_replay_row:
            errors.append(f"Appendix A EN §{sec_prefix}.3 missing 'Catastrophic Forgetting & Text Replay' row")
    else:
        # Future-proof Top-25 single-table mode for EN Appendix A
        top25_rows = _parse_top25_table(sec_body, expect_cols=4)
        if top25_rows is None or len(top25_rows) != EXPECTED_TOP25_COUNT:
            got = 0 if top25_rows is None else len(top25_rows)
            errors.append(
                f"Appendix A EN §{sec_prefix}.3 Top-25 row count mismatch: got {got}, expected {EXPECTED_TOP25_COUNT}"
            )
            return errors
        ssot_all_words = {gid: _norm_en_words(ent["en_term"]) for gid, ent in en_entries.items()}
        found_replay_row = False
        for idx, ce in enumerate(top25_rows, 1):
            if len(ce) != 4 or any(not c for c in ce):
                errors.append(f"Appendix A EN §{sec_prefix}.3 Top-25 row {idx} malformed (expected 4 non-empty cols)")
                continue
            row_words = _norm_en_words(ce[0])
            if not any(row_words & gw for gw in ssot_all_words.values()):
                errors.append(
                    f"Appendix A EN §{sec_prefix}.3 Top-25 row {idx} ({ce[0]!r}) not matched in docs/glossary.md"
                )
            if "Catastrophic Forgetting" in ce[0]:
                found_replay_row = True
                if "15–30%" not in ce[1] or "~50%" not in ce[1] or f"#sec-{sec_prefix}-1-3" not in ce[1]:
                    errors.append(
                        f"Appendix A EN §{sec_prefix}.3 Top-25 Catastrophic Forgetting row missing two-tier ratio or #sec-{sec_prefix}-1-3"
                    )
        if not found_replay_row:
            errors.append(f"Appendix A EN §{sec_prefix}.3 Top-25 missing Catastrophic Forgetting row")

    return errors


def validate_invariants(root: Path, glossary_text: str, ch20_zh: str, ch20_en: str) -> list[str]:
    stage = _get_workflow_stage(root)
    zh_entries, en_entries, glossary_group_counts, errors = _validate_glossary_ssot(
        glossary_text, stage=stage
    )
    errors.extend(_validate_glossary_ssot_json(root, zh_entries, en_entries))

    app_a_file, app_a_sec, _ = _appendix_a_spec(root)
    use_v3 = _is_v3_appendix_a(root, app_a_file=app_a_file, sec_prefix=app_a_sec)
    size_targets = [(f"chapters/{app_a_file}", ch20_zh)]
    if stage != "zh_rewrite":
        size_targets.append((f"chapters_en/{app_a_file}", ch20_en))
    for label, text in size_targets:
        b = len(text.encode("utf-8"))
        if b > MAX_CH20_BYTES:
            errors.append(f"{label} exceeds {MAX_CH20_BYTES // 1024} KB limit: {b} bytes")

    errors.extend(
        _validate_appendix_a_zh_top25(
            ch20_zh,
            zh_entries,
            en_entries,
            glossary_group_counts,
            sec_prefix=app_a_sec,
            v3_mode=use_v3,
        )
    )
    if stage != "zh_rewrite":
        errors.extend(
            _validate_appendix_a_en_sec21_3(
                ch20_en,
                en_entries,
                glossary_group_counts,
                sec_prefix=app_a_sec,
                v3_mode=use_v3,
            )
        )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--check", action="store_true", help="Verify SSOT parity without writing")
    mode.add_argument("--write", action="store_true", help="Synchronize glossary and Appendix A glossary metadata deterministically (default)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    args = parser.parse_args()

    root = args.root.resolve()
    stage = _get_workflow_stage(root)
    zh_only = stage == "zh_rewrite"
    app_a_file, app_a_sec, _ = _appendix_a_spec(root)
    use_v3 = _is_v3_appendix_a(root, app_a_file=app_a_file, sec_prefix=app_a_sec)
    zh_label = f"chapters/{app_a_file}"
    en_label = f"chapters_en/{app_a_file}"
    glossary_path = root / "docs" / "glossary.md"
    ch20_zh_path = root / "chapters" / app_a_file
    ch20_en_path = root / "chapters_en" / app_a_file

    orig_glossary = glossary_path.read_text(encoding="utf-8")
    orig_ch20_zh = ch20_zh_path.read_text(encoding="utf-8")
    orig_ch20_en = (
        ch20_en_path.read_text(encoding="utf-8")
        if (not zh_only or ch20_en_path.is_file())
        else ""
    )
    zh_reps = _ch_app_a_zh_replacements(app_a_sec)
    en_reps = _ch_app_a_en_replacements(app_a_sec)

    if args.check:
        check_errors = validate_invariants(root, orig_glossary, orig_ch20_zh, orig_ch20_en)
        zh_entries: dict[str, dict[str, str]] = {}
        en_entries: dict[str, dict[str, str]] = {}
        try:
            new_glossary = build_glossary_text(orig_glossary, root=root, stage=stage)
            zh_entries, en_entries, group_counts, _ = _validate_glossary_ssot(new_glossary, stage=stage)
            new_ch20_zh = patch_ch20_sec20_3(
                orig_ch20_zh,
                zh_reps,
                zh_label,
                sec_prefix=app_a_sec,
                group_counts=group_counts,
                allow_top25=True,
                v3_mode=use_v3,
            )
            if zh_only:
                new_ch20_en = orig_ch20_en
            else:
                new_ch20_en = patch_ch20_sec20_3(
                    orig_ch20_en,
                    en_reps,
                    en_label,
                    sec_prefix=app_a_sec,
                    group_counts=group_counts,
                    allow_top25=True,
                    v3_mode=use_v3,
                )
        except ValueError as exc:
            check_errors.append(str(exc))
            new_glossary, new_ch20_zh, new_ch20_en = orig_glossary, orig_ch20_zh, orig_ch20_en
        if check_errors:
            for err in check_errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            return 1
        drifts = []
        if orig_glossary != new_glossary:
            drifts.append("docs/glossary.md")
        if orig_ch20_zh != new_ch20_zh:
            drifts.append(zh_label)
        if not zh_only and orig_ch20_en != new_ch20_en:
            drifts.append(en_label)
        if drifts:
            print(f"[DRIFT] Out of sync with SSOT: {', '.join(drifts)}", file=sys.stderr)
            return 1
        sec_tag = "§A.6" if use_v3 else f"§{app_a_sec}.3"
        if zh_only:
            print(
                f"[OK] ZH glossary SSOT verified (workflow_stage=zh_rewrite): docs/glossary.md "
                f"({len(zh_entries)} ZH) + Appendix A ZH {sec_tag} + schema/glossary_ssot.json aligned "
                f"(EN {en_label} sync deferred until bilingual_release)."
            )
        elif use_v3:
            print(
                f"[OK] Bilingual glossary SSOT verified: docs/glossary.md "
                f"({len(zh_entries)} ZH, {len(en_entries)} EN, 0 CJK) "
                f"+ Appendix A ZH {sec_tag} & EN {sec_tag} single-source links aligned."
            )
        else:
            print(
                f"[OK] Bilingual glossary SSOT verified: docs/glossary.md "
                f"({len(zh_entries)} ZH, {len(en_entries)} EN, 0 CJK) "
                f"+ Appendix A ZH {sec_tag} Top-{EXPECTED_TOP25_COUNT} & EN {sec_tag} aligned."
            )
        return 0

    new_glossary = build_glossary_text(orig_glossary, root=root, stage=stage)
    _, _, group_counts, _ = _validate_glossary_ssot(new_glossary, stage=stage)
    new_ch20_zh = patch_ch20_sec20_3(
        orig_ch20_zh,
        zh_reps,
        zh_label,
        sec_prefix=app_a_sec,
        group_counts=group_counts,
        allow_top25=True,
        v3_mode=use_v3,
    )
    if zh_only:
        new_ch20_en = orig_ch20_en
    else:
        new_ch20_en = patch_ch20_sec20_3(
            orig_ch20_en,
            en_reps,
            en_label,
            sec_prefix=app_a_sec,
            group_counts=group_counts,
            allow_top25=True,
            v3_mode=use_v3,
        )

    errors = validate_invariants(root, new_glossary, new_ch20_zh, new_ch20_en)
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    drifts: list[str] = []
    if orig_glossary != new_glossary:
        drifts.append("docs/glossary.md")
    if orig_ch20_zh != new_ch20_zh:
        drifts.append(zh_label)
    if not zh_only and orig_ch20_en != new_ch20_en:
        drifts.append(en_label)

    if orig_glossary != new_glossary:
        glossary_path.write_text(new_glossary, encoding="utf-8")
    if orig_ch20_zh != new_ch20_zh:
        ch20_zh_path.write_text(new_ch20_zh, encoding="utf-8")
    if not zh_only and orig_ch20_en != new_ch20_en:
        ch20_en_path.write_text(new_ch20_en, encoding="utf-8")
    print(f"[WROTE] Updated {len(drifts)} file(s): {', '.join(drifts) if drifts else '(already in sync)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
