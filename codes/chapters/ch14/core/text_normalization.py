"""Chapter 14 text-metric kernel: exact Levenshtein WER/CER/MER/cpWER & normalizer traps.

Textbook anchors:
    - Chapter 14 §14.3.1: Minimum edit distance, WER/CER/MER invariants & cpWER — Eq. (14-2)–(14-5)
    - Chapter 14 §14.3.2: Five Whisper-style English normalizer traps & CJK regex hazards

Epistemic classification:
    - [Exact Algorithm] All edit-distance, tokenization, normalization, and K! permutation
      cpWER computations are exact deterministic algorithms (pure Python + NumPy).
"""
from __future__ import annotations

from itertools import permutations
import re
import unicodedata
from typing import Any, Sequence

import numpy as np

__all__ = [
    "basic_normalize",
    "compute_cer",
    "compute_cpwer",
    "compute_mer",
    "compute_wer",
    "evaluate_normalizer_bias_suite",
    "levenshtein_align",
    "tokenize_cer",
    "tokenize_mer",
    "tokenize_wer",
    "whisper_cjk_unsafe_normalize",
    "whisper_style_normalize",
]

# Deterministic Whisper-style English normalization lexicons (§14.3.2)
_CONTRACTION_MAP: dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "we're": "we are",
    "we've": "we have",
    "they're": "they are",
    "they've": "they have",
    "you're": "you are",
    "you've": "you have",
    "let's": "let us",
}

_UK_TO_US_MAP: dict[str, str] = {
    "colour": "color",
    "colours": "colors",
    "behaviour": "behavior",
    "recognise": "recognize",
    "recognised": "recognized",
    "centre": "center",
    "cancelled": "canceled",
    "analyse": "analyze",
    "favour": "favor",
    "programme": "program",
    "travelling": "traveling",
    "organisation": "organization",
}

_SMALL_NUMS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS_NUMS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_MER_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def levenshtein_align(
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
) -> dict[str, Any]:
    """[Exact Algorithm] Minimum edit-distance DP with N_S, N_D, N_I, N_C breakdown.

    Anchors: Chapter 14 §14.3.1, Eq. (14-2)–(14-4).
    Global notation N6 compliance:
        N_S = substitutions, N_D = deletions, N_I = insertions, N_C = correct.
        Invariants: N_C + N_S + N_D == len(ref), N_C + N_S + N_I == len(hyp).
    """
    ref = list(ref_tokens)
    hyp = list(hyp_tokens)
    m = len(ref)
    n = len(hyp)

    dp = np.zeros((m + 1, n + 1), dtype=np.int64)  # (M+1, N+1) Wagner-Fischer cost table
    bp = np.zeros((m + 1, n + 1), dtype=np.int8)   # (M+1, N+1) backpointer: 0=C, 1=S, 2=D, 3=I

    for i in range(1, m + 1):
        dp[i, 0] = i
        bp[i, 0] = 2
    for j in range(1, n + 1):
        dp[0, j] = j
        bp[0, j] = 3

    for i in range(1, m + 1):
        r_tok = ref[i - 1]
        for j in range(1, n + 1):
            if r_tok == hyp[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
                bp[i, j] = 0
            else:
                c_sub = dp[i - 1, j - 1] + 1
                c_del = dp[i - 1, j] + 1
                c_ins = dp[i, j - 1] + 1
                # Why: deterministic tie-breaking (sub <= del <= ins) guarantees reproducible
                # (N_S, N_D, N_I) breakdowns across platforms when optimal paths tie.
                if c_sub <= c_del and c_sub <= c_ins:
                    dp[i, j] = c_sub
                    bp[i, j] = 1
                elif c_del <= c_ins:
                    dp[i, j] = c_del
                    bp[i, j] = 2
                else:
                    dp[i, j] = c_ins
                    bp[i, j] = 3

    # Backtrack optimal alignment from (m, n) -> (0, 0)
    i, j = m, n
    ops: list[tuple[str, str, str]] = []
    n_correct = 0
    n_sub = 0
    n_del = 0
    n_ins = 0
    while i > 0 or j > 0:
        code = int(bp[i, j])
        if code == 0:
            ops.append(("C", ref[i - 1], hyp[j - 1]))
            n_correct += 1
            i -= 1
            j -= 1
        elif code == 1:
            ops.append(("S", ref[i - 1], hyp[j - 1]))
            n_sub += 1
            i -= 1
            j -= 1
        elif code == 2:
            ops.append(("D", ref[i - 1], ""))
            n_del += 1
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            n_ins += 1
            j -= 1
    ops.reverse()

    edit_dist = n_sub + n_del + n_ins
    if m == 0:
        # Why: hallucinating words on an empty reference yields infinite WER, never 0.0.
        err_rate = 0.0 if edit_dist == 0 else float("inf")
    else:
        err_rate = float(edit_dist) / float(m)

    return {
        "n_ref": m,
        "n_hyp": n,
        "n_correct": n_correct,
        "n_sub": n_sub,
        "n_del": n_del,
        "n_ins": n_ins,
        "edit_distance": edit_dist,
        "error_rate": err_rate,
        "ops": ops,
    }


def _convert_english_number_words(tokens: list[str]) -> list[str]:
    """Convert grammatically valid English number phrases (years, hundreds, compounds) to digits.

    Why: a finite-state parser avoids summing adjacent standalone digits (e.g., 'one two three'
    stays '1 2 3' rather than '6') while normalizing spoken years like 'twenty twenty six' -> '2026'.
    """
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        # Spoken 4-digit year pattern like "twenty twenty six" -> "2026"
        if tok in ("nineteen", "twenty") and i + 1 < n and tokens[i + 1] in _TENS_NUMS:
            century = _SMALL_NUMS[tok] if tok in _SMALL_NUMS else _TENS_NUMS[tok]
            tens_val = _TENS_NUMS[tokens[i + 1]]
            if i + 2 < n and tokens[i + 2] in _SMALL_NUMS and 1 <= _SMALL_NUMS[tokens[i + 2]] <= 9:
                year = century * 100 + tens_val + _SMALL_NUMS[tokens[i + 2]]
                out.append(str(year))
                i += 3
                continue
            year = century * 100 + tens_val
            out.append(str(year))
            i += 2
            continue

        # Parse a single grammatically valid integer phrase (up to 999,999)
        if tok in _SMALL_NUMS or tok in _TENS_NUMS:
            total = 0
            current = 0
            state = "start"  # 'start' | 'unit' | 'teen' | 'tens' | 'hundred' | 'thousand'
            j = i
            while j < n:
                w = tokens[j]
                if w in _SMALL_NUMS:
                    v = _SMALL_NUMS[w]
                    if state == "start":
                        current = v
                        state = "unit" if 1 <= v <= 9 else "teen"
                        j += 1
                    elif state == "tens" and 1 <= v <= 9:
                        current += v
                        state = "unit"
                        j += 1
                    elif state in ("hundred", "thousand"):
                        current += v
                        state = "unit" if 1 <= v <= 9 else "teen"
                        j += 1
                    else:
                        break
                elif w in _TENS_NUMS:
                    v = _TENS_NUMS[w]
                    if state in ("start", "hundred", "thousand"):
                        current += v
                        state = "tens"
                        j += 1
                    else:
                        break
                elif w == "hundred" and state == "unit" and current > 0:
                    current *= 100
                    state = "hundred"
                    j += 1
                elif w == "thousand" and state in ("unit", "teen", "tens", "hundred") and current > 0:
                    total += current * 1000
                    current = 0
                    state = "thousand"
                    j += 1
                elif w == "and" and state in ("hundred", "thousand") and j + 1 < n and (
                    tokens[j + 1] in _SMALL_NUMS or tokens[j + 1] in _TENS_NUMS
                ):
                    j += 1
                else:
                    break
            out.append(str(total + current))
            i = j
            continue

        out.append(tok)
        i += 1
    return out


def basic_normalize(text: str) -> str:
    """[Exact Algorithm] Lowercase + NFKC + strip punctuation without ITN/contraction rewriting (§14.3.2)."""
    s = unicodedata.normalize("NFKC", text).lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def whisper_style_normalize(text: str) -> str:
    """[Exact Algorithm] Idempotent Whisper-style English normalizer for trap analysis (§14.3.2).

    Rewrites currencies, percentage signs, contractions, UK/US spelling variants,
    hyphenated compounds, spoken English numbers, and strips punctuation/case.
    """
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    # Remove thousands commas inside digits: 1,200 -> 1200
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    # Currency prefix: $500 -> 500 dollars
    s = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 dollars", s)
    # Percent symbol: 15% -> 15 percent
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", s)
    # Replace hyphens with space so "thirty-five" matches "thirty five"
    s = s.replace("-", " ")
    # Expand contractions before stripping apostrophes so "don't" -> "do not"
    raw_words = re.findall(r"[a-z0-9']+|\S", s)
    expanded: list[str] = []
    for w in raw_words:
        if w in _CONTRACTION_MAP:
            expanded.extend(_CONTRACTION_MAP[w].split())
        else:
            cleaned = re.sub(r"[^a-z0-9]", "", w)
            if cleaned:
                expanded.append(_UK_TO_US_MAP.get(cleaned, cleaned))
    converted = _convert_english_number_words(expanded)
    return " ".join(converted)


def whisper_cjk_unsafe_normalize(text: str) -> str:
    """[Exact Algorithm] Trap #3 anti-pattern: English-only ASCII regex applied to CJK text (§14.3.2).

    Why: stripping only ASCII punctuation leaves full-width CJK punctuation unmatched and
    glues unspaced Han clauses into single whitespace tokens, inflating WER artificially.
    """
    s = text.lower()
    s = re.sub(r"[.,!?;:\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def code_switching_examples() -> dict[str, dict[str, list[int]]]:
    """Shared inputs for E14-03 and Figure 65. Each pair is [edits, reference units]."""
    pairs = {
        "equiv": ("我们今天用 Python 跑一个 Transformer 模型，效果很好。",
                  "我们今天用 python 跑一个 Transformer 模型, 效果很好"),
        "one_word": ("请打开 Whisper 模型", "请打开 WavLM 模型"),
    }
    examples = {}
    for key, (ref, hyp) in pairs.items():
        alignments = {
            "unsafe_regex": compute_wer(ref, hyp, normalizer="whisper_cjk_unsafe"),
            "cer": compute_cer(ref, hyp, strip_whitespace=True, strip_punct=False),
            "mer": compute_mer(ref, hyp),
        }
        examples[key] = {
            metric: [result["edit_distance"], result["n_ref"]]
            for metric, result in alignments.items()
        }
    return examples


def tokenize_wer(text: str) -> list[str]:
    """[Exact Algorithm] Whitespace word tokenizer (§14.3.1)."""
    s = text.strip()
    return s.split() if s else []


def tokenize_cer(text: str, strip_whitespace: bool = True, strip_punct: bool = False) -> list[str]:
    """[Exact Algorithm] Character tokenizer for CER (mandatory for CJK / Thai, §14.3.1)."""
    s = text
    if strip_punct:
        s = re.sub(r"[^\w\s\u4e00-\u9fff]", "", s)
    if strip_whitespace:
        s = re.sub(r"\s+", "", s)
    return list(s)


def tokenize_mer(text: str, lowercase_latin: bool = True) -> list[str]:
    """[Exact Algorithm] Mixed Error Rate tokenizer: CJK per character, Latin/digits per word (§14.3.1)."""
    s = unicodedata.normalize("NFKC", text)
    if lowercase_latin:
        s = s.lower()
    return _MER_TOKEN_RE.findall(s)


def _apply_normalizer(text: str, mode: str) -> str:
    if mode == "raw":
        return text.strip()
    if mode == "basic":
        return basic_normalize(text)
    if mode == "whisper_en":
        return whisper_style_normalize(text)
    if mode == "whisper_cjk_unsafe":
        return whisper_cjk_unsafe_normalize(text)
    raise ValueError(f"Unsupported normalizer mode: {mode}")


def compute_wer(ref: str, hyp: str, normalizer: str = "raw") -> dict[str, Any]:
    """[Exact Algorithm] Exact WER with symmetric or asymmetric normalizer modes (§14.3.1–§14.3.2, Eq. 14-2)."""
    if normalizer == "asymmetric_hyp_only":
        # Why: reproduces the common leaderboard bug of normalizing model hyp but leaving ref raw.
        r_str = ref.strip()
        h_str = whisper_style_normalize(hyp)
    else:
        r_str = _apply_normalizer(ref, normalizer)
        h_str = _apply_normalizer(hyp, normalizer)
    res = levenshtein_align(tokenize_wer(r_str), tokenize_wer(h_str))
    res["ref_norm"] = r_str
    res["hyp_norm"] = h_str
    res["wer"] = res["error_rate"]
    return res


def compute_cer(
    ref: str,
    hyp: str,
    *,
    strip_whitespace: bool = True,
    strip_punct: bool = False,
) -> dict[str, Any]:
    """[Exact Algorithm] Exact Character Error Rate (CER, §14.3.1)."""
    res = levenshtein_align(
        tokenize_cer(ref, strip_whitespace=strip_whitespace, strip_punct=strip_punct),
        tokenize_cer(hyp, strip_whitespace=strip_whitespace, strip_punct=strip_punct),
    )
    res["cer"] = res["error_rate"]
    return res


def compute_mer(ref: str, hyp: str, *, lowercase_latin: bool = True) -> dict[str, Any]:
    """[Exact Algorithm] Exact Mixed Error Rate (MER) for CJK-English code-switching (§14.3.1)."""
    res = levenshtein_align(
        tokenize_mer(ref, lowercase_latin=lowercase_latin),
        tokenize_mer(hyp, lowercase_latin=lowercase_latin),
    )
    res["mer"] = res["error_rate"]
    return res


def evaluate_normalizer_bias_suite(
    pairs: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """[Exact Algorithm] Quantify WER shift across raw, basic, Whisper, and asymmetric modes (§14.3.2).

    Args:
        pairs: sequence of (category, ref_text, hyp_text).
    """
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("raw", "basic", "whisper_en", "asymmetric_hyp_only"):
        tot_s = tot_d = tot_i = tot_ref = 0
        per_item: list[dict[str, Any]] = []
        for cat, ref, hyp in pairs:
            r = compute_wer(ref, hyp, normalizer=mode)
            tot_s += r["n_sub"]
            tot_d += r["n_del"]
            tot_i += r["n_ins"]
            tot_ref += r["n_ref"]
            per_item.append(
                {
                    "category": cat,
                    "wer": r["wer"],
                    "n_ref": r["n_ref"],
                    "n_sub": r["n_sub"],
                    "n_del": r["n_del"],
                    "n_ins": r["n_ins"],
                }
            )
        micro_wer = (tot_s + tot_d + tot_i) / tot_ref if tot_ref > 0 else 0.0
        macro_wer = float(np.mean([item["wer"] for item in per_item])) if per_item else 0.0
        by_mode[mode] = {
            "micro_wer": micro_wer,
            "macro_wer": macro_wer,
            "n_ref": tot_ref,
            "n_sub": tot_s,
            "n_del": tot_d,
            "n_ins": tot_i,
            "items": per_item,
        }

    return {
        "modes": by_mode,
        "raw_minus_whisper_pp": (
            by_mode["raw"]["micro_wer"] - by_mode["whisper_en"]["micro_wer"]
        ) * 100.0,
        "asymmetric_minus_whisper_pp": (
            by_mode["asymmetric_hyp_only"]["micro_wer"] - by_mode["whisper_en"]["micro_wer"]
        ) * 100.0,
    }


def compute_cpwer(
    ref_by_speaker: dict[str, str | Sequence[str]],
    hyp_by_speaker: dict[str, str | Sequence[str]],
    *,
    normalizer: str = "whisper_en",
) -> dict[str, Any]:
    """[Exact Algorithm] Exact Concatenated Minimum-Permutation WER (cpWER, MeetEval).

    Anchors: Chapter 14 §14.3.1, Eq. (14-5).
    Concatenates each speaker's utterances in order and minimizes total edit distance
    across all K! speaker assignments.
    """
    def _concat(val: str | Sequence[str]) -> str:
        return val if isinstance(val, str) else " ".join(val)

    ref_keys = sorted(ref_by_speaker.keys())
    hyp_keys = sorted(hyp_by_speaker.keys())
    k = max(len(ref_keys), len(hyp_keys))
    if k == 0:
        return {"cpwer": 0.0, "unpermuted_wer": 0.0, "n_ref": 0, "best_mapping": {}}
    if k > 8:
        raise ValueError("Exact cpWER permutation search supports at most 8 speakers")

    # Pad mismatched speaker counts with empty virtual tracks so every permutation is bijective.
    ref_slots = ref_keys + [f"__pad_ref_{i}" for i in range(k - len(ref_keys))]
    hyp_slots = hyp_keys + [f"__pad_hyp_{i}" for i in range(k - len(hyp_keys))]

    ref_toks = [
        tokenize_wer(_apply_normalizer(_concat(ref_by_speaker.get(s, "")), normalizer))
        for s in ref_slots
    ]
    hyp_toks = [
        tokenize_wer(_apply_normalizer(_concat(hyp_by_speaker.get(s, "")), normalizer))
        for s in hyp_slots
    ]

    # Precompute K x K pairwise alignment matrix: (K, K) dict grid
    pair_res = [[levenshtein_align(ref_toks[i], hyp_toks[j]) for j in range(k)] for i in range(k)]
    tot_ref = sum(len(t) for t in ref_toks)

    # Identity (unpermuted) assignment cost — exposes raw label-swap penalty
    id_edits = sum(pair_res[i][i]["edit_distance"] for i in range(k))
    unpermuted_wer = id_edits / tot_ref if tot_ref > 0 else (0.0 if id_edits == 0 else float("inf"))

    best_edits = None
    best_perm = None
    for perm in permutations(range(k)):
        edits = sum(pair_res[i][perm[i]]["edit_distance"] for i in range(k))
        if best_edits is None or edits < best_edits:
            best_edits = edits
            best_perm = perm

    assert best_perm is not None and best_edits is not None
    n_sub = sum(pair_res[i][best_perm[i]]["n_sub"] for i in range(k))
    n_del = sum(pair_res[i][best_perm[i]]["n_del"] for i in range(k))
    n_ins = sum(pair_res[i][best_perm[i]]["n_ins"] for i in range(k))
    mapping = {ref_slots[i]: hyp_slots[best_perm[i]] for i in range(k)}

    return {
        "cpwer": best_edits / tot_ref if tot_ref > 0 else (0.0 if best_edits == 0 else float("inf")),
        "unpermuted_wer": unpermuted_wer,
        "n_ref": tot_ref,
        "n_sub": n_sub,
        "n_del": n_del,
        "n_ins": n_ins,
        "edit_distance": best_edits,
        "best_mapping": mapping,
    }
