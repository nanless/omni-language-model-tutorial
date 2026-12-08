"""Chapter 13 core algorithms: edit-distance WER/CER/MER/cpWER, normalizer traps,
SIM-o vs SIM-r bias, cross-panel MOS & proxy audits, Bradley-Terry MLE + bootstrap CI,
unbiased FAD_inf, 4-layer license compatibility gate, and hard-constraint Pareto selector.

All kernels use pure Python + NumPy (zero GPU, deterministic, fast on CPU).
"""
from __future__ import annotations

from itertools import permutations
import math
import re
import unicodedata
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Levenshtein Edit Distance & Text Normalizer Traps (WER/CER/MER/cpWER)
# ---------------------------------------------------------------------------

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
    """Exact minimum edit-distance alignment with N_S, N_D, N_I, N_C breakdown.

    Global notation N6 compliance:
        N_S = substitutions, N_D = deletions, N_I = insertions, N_C = correct.
        Invariants: N_C + N_S + N_D == len(ref), N_C + N_S + N_I == len(hyp).
    """
    ref = list(ref_tokens)
    hyp = list(hyp_tokens)
    m = len(ref)
    n = len(hyp)

    dp = np.zeros((m + 1, n + 1), dtype=np.int64)
    bp = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=match, 1=sub, 2=del, 3=ins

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
                # Deterministic tie-breaking: sub <= del <= ins
                if c_sub <= c_del and c_sub <= c_ins:
                    dp[i, j] = c_sub
                    bp[i, j] = 1
                elif c_del <= c_ins:
                    dp[i, j] = c_del
                    bp[i, j] = 2
                else:
                    dp[i, j] = c_ins
                    bp[i, j] = 3

    # Backtrack alignment operations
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

    Strictly avoids summing adjacent standalone digits (e.g. 'one two three' -> '1 2 3').
    """
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        # Spoken 4-digit year pattern like "twenty twenty six" -> "2026"
        if (
            tok in ("nineteen", "twenty")
            and i + 1 < n
            and tokens[i + 1] in _TENS_NUMS
        ):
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
    """Lowercase and strip ASCII punctuation without number/contraction rewriting."""
    s = unicodedata.normalize("NFKC", text).lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def whisper_style_normalize(text: str) -> str:
    """Deterministic Whisper-style English normalizer for reproducible trap analysis.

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
    # Expand contractions before stripping apostrophes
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
    """Demonstrates Trap #3: applying English-only ASCII regex normalizer to CJK code-switching.

    Preserves full-width CJK punctuation mismatch or glues unspaced CJK clauses into a
    single whitespace-delimited token, distorting word-level edit counts.
    """
    s = text.lower()
    # Naive ASCII-only punctuation stripping misses full-width CJK punctuation
    # and treats contiguous Han characters as a single whitespace token.
    s = re.sub(r"[.,!?;:\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize_wer(text: str) -> list[str]:
    """Whitespace word tokenizer."""
    s = text.strip()
    return s.split() if s else []


def tokenize_cer(text: str, strip_whitespace: bool = True, strip_punct: bool = False) -> list[str]:
    """Character tokenizer for CER (mandatory for CJK / Thai)."""
    s = text
    if strip_punct:
        s = re.sub(r"[^\w\s\u4e00-\u9fff]", "", s)
    if strip_whitespace:
        s = re.sub(r"\s+", "", s)
    return list(s)


def tokenize_mer(text: str, lowercase_latin: bool = True) -> list[str]:
    """Mixed Error Rate tokenizer: CJK per character, Latin/digits per word."""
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
    """Compute exact WER with selectable symmetric or asymmetric normalization."""
    if normalizer == "asymmetric_hyp_only":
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
    """Compute exact Character Error Rate (CER)."""
    res = levenshtein_align(
        tokenize_cer(ref, strip_whitespace=strip_whitespace, strip_punct=strip_punct),
        tokenize_cer(hyp, strip_whitespace=strip_whitespace, strip_punct=strip_punct),
    )
    res["cer"] = res["error_rate"]
    return res


def compute_mer(ref: str, hyp: str, *, lowercase_latin: bool = True) -> dict[str, Any]:
    """Compute exact Mixed Error Rate (MER) for CJK-English code-switching."""
    res = levenshtein_align(
        tokenize_mer(ref, lowercase_latin=lowercase_latin),
        tokenize_mer(hyp, lowercase_latin=lowercase_latin),
    )
    res["mer"] = res["error_rate"]
    return res


def evaluate_normalizer_bias_suite(
    pairs: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Quantify WER distortion across raw, Whisper-normalized, and asymmetric protocols.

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
    """Exact Concatenated Minimum-Permutation WER (cpWER, MeetEval convention).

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

    # Precompute K x K pairwise alignment matrix
    pair_res = [[levenshtein_align(ref_toks[i], hyp_toks[j]) for j in range(k)] for i in range(k)]
    tot_ref = sum(len(t) for t in ref_toks)

    # Identity (unpermuted) assignment cost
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


# ---------------------------------------------------------------------------
# 2. SIM-o vs SIM-r Bias, Cross-Panel MOS Drift, Proxy & DEAF/Order-Bias Audits
# ---------------------------------------------------------------------------

def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def simulate_sim_o_vs_sim_r(
    rng: np.random.Generator,
    *,
    n_utterances: int = 80,
    dim: int = 64,
    alpha_resyn: float = 0.72,
    gamma_gen: float = 0.66,
    eta_content: float = 0.55,
    beta_coloration: float = 0.68,
    noise_std: float = 0.08,
) -> dict[str, float]:
    """Hypersphere model of SIM-o (vs raw prompt) and SIM-r (vs codec-resynthesized prompt).

    Analytical zero-noise identities (for orthogonal speaker u_s, content v_1, codec c):
        SIM-o = gamma / sqrt(gamma^2 + eta^2 + beta^2)
        SIM-r = (alpha * gamma + beta^2) / (sqrt(alpha^2 + beta^2) * sqrt(gamma^2 + eta^2 + beta^2))
    Shared codec coloration beta * c adds +beta^2 in SIM-r numerator, creating
    systematic positive inflation and even rank inversions across codecs.
    """
    # Reserve axis 0 for shared codec coloration direction c; speaker/content live in dim-1 orthogonal space
    c_vec = np.zeros((1, dim), dtype=np.float64)
    c_vec[0, 0] = 1.0

    # Random orthogonal speaker u_s and independent content v_1 in dims [1:]
    raw_u = rng.standard_normal((n_utterances, dim))
    raw_u[:, 0] = 0.0
    u_spk = _unit_rows(raw_u)

    raw_v = rng.standard_normal((n_utterances, dim))
    raw_v[:, 0] = 0.0
    # Gram-Schmidt orthogonalize content against speaker
    proj = np.sum(raw_v * u_spk, axis=1, keepdims=True) * u_spk
    v_content = _unit_rows(raw_v - proj)

    eps1 = rng.standard_normal((n_utterances, dim)) * (noise_std / math.sqrt(dim))
    eps2 = rng.standard_normal((n_utterances, dim)) * (noise_std / math.sqrt(dim))

    e_ref = u_spk
    e_resyn = _unit_rows(alpha_resyn * u_spk + beta_coloration * c_vec + eps1)
    e_gen = _unit_rows(gamma_gen * u_spk + eta_content * v_content + beta_coloration * c_vec + eps2)

    sim_o = np.sum(e_gen * e_ref, axis=1)
    sim_r = np.sum(e_gen * e_resyn, axis=1)

    denom_gen = math.sqrt(gamma_gen**2 + eta_content**2 + beta_coloration**2)
    denom_resyn = math.sqrt(alpha_resyn**2 + beta_coloration**2)
    theo_sim_o = gamma_gen / denom_gen
    theo_sim_r = (alpha_resyn * gamma_gen + beta_coloration**2) / (denom_resyn * denom_gen)

    return {
        "mean_sim_o": float(np.mean(sim_o)),
        "mean_sim_r": float(np.mean(sim_r)),
        "mean_bias_r_minus_o": float(np.mean(sim_r - sim_o)),
        "std_sim_o": float(np.std(sim_o, ddof=1)),
        "std_sim_r": float(np.std(sim_r, ddof=1)),
        "theory_sim_o": float(theo_sim_o),
        "theory_sim_r": float(theo_sim_r),
        "theory_bias": float(theo_sim_r - theo_sim_o),
    }


def simulate_cross_panel_mos_shift(
    true_qualities: Sequence[float],
    panel_a_idx: Sequence[int],
    panel_b_idx: Sequence[int],
    rng: np.random.Generator,
    *,
    n_raters: int = 30,
    anchor_weight: float = 0.25,
    rater_sigma: float = 0.35,
) -> dict[str, Any]:
    """Demonstrate Red Line #1: range-equalizing / anchor-shift bias across two MOS panels.

    Under ITU-T P.800 ACR, raters implicitly stretch scores toward [1, 5] relative to the
    stimulus range inside their own panel. Placing the identical target system inside a
    weak-anchor panel vs. a strong-anchor panel shifts its absolute MOS by ~0.5+ points,
    while paired same-panel CMOS (-3..+3) preserves exact ordering with tight 95% CI.
    """
    q = np.asarray(true_qualities, dtype=np.float64)

    def _run_panel(indices: Sequence[int]) -> dict[int, dict[str, float]]:
        sub = q[list(indices)]
        p_min, p_max = float(np.min(sub)), float(np.max(sub))
        span = max(p_max - p_min, 1e-6)
        out: dict[int, dict[str, float]] = {}
        for idx in indices:
            # Range-equalized perceived expectation mixes absolute quality & within-panel stretch
            rel_scaled = 1.3 + 3.4 * ((q[idx] - p_min) / span)
            mu = (1.0 - anchor_weight) * q[idx] + anchor_weight * rel_scaled
            ratings = np.clip(rng.normal(mu, rater_sigma, size=n_raters), 1.0, 5.0)
            mean_val = float(np.mean(ratings))
            se = float(np.std(ratings, ddof=1) / math.sqrt(n_raters))
            # t_{0.975, df=29} = 2.0452 (use 1.96 + small-sample correction for general n_raters)
            t_crit = 2.0452 if n_raters == 30 else 1.96 + 2.5 / max(n_raters - 1, 1)
            out[int(idx)] = {
                "mean_mos": mean_val,
                "ci95_half": float(t_crit * se),
                "expected_mu": float(mu),
            }
        return out

    panel_a = _run_panel(panel_a_idx)
    panel_b = _run_panel(panel_b_idx)

    shared = sorted(set(panel_a_idx).intersection(panel_b_idx))
    shifts = {
        idx: panel_a[idx]["mean_mos"] - panel_b[idx]["mean_mos"]
        for idx in shared
    }

    # Paired CMOS between first two systems in panel_b (or shared vs stronger baseline)
    sys_a, sys_b = int(panel_b_idx[0]), int(panel_b_idx[-1])
    true_diff = float(q[sys_b] - q[sys_a])
    cmos_samples = np.clip(
        rng.normal(1.2 * true_diff, 0.25, size=n_raters),
        -3.0,
        3.0,
    )
    cmos_mean = float(np.mean(cmos_samples))
    cmos_se = float(np.std(cmos_samples, ddof=1) / math.sqrt(n_raters))
    t_crit = 2.0452 if n_raters == 30 else 1.96 + 2.5 / max(n_raters - 1, 1)

    return {
        "panel_a": panel_a,
        "panel_b": panel_b,
        "shared_indices": shared,
        "cross_panel_shifts": shifts,
        "paired_cmos": {
            "sys_low": sys_a,
            "sys_high": sys_b,
            "true_diff": true_diff,
            "cmos_mean": cmos_mean,
            "cmos_ci95_half": float(t_crit * cmos_se),
        },
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) handling ties deterministically."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Spearman rank correlation rho in [-1, 1]."""
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = math.sqrt(float(np.sum(rx_c**2) * np.sum(ry_c**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx_c * ry_c) / denom)


def kendall_tau_a(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Kendall tau-a rank correlation over all n(n-1)/2 pairs."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    n = len(ax)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = ax[i] - ax[j]
            dy = ay[i] - ay[j]
            prod = dx * dy
            if prod > 0:
                conc += 1
            elif prod < 0:
                disc += 1
    total_pairs = n * (n - 1) // 2
    return float((conc - disc) / total_pairs)


def proxy_calibration_and_ceiling_audit() -> dict[str, Any]:
    """Quantify neural MOS ceiling compression vs. multi-axis human blind preference.

    Constructs an 8-system cohort spanning low-quality artifacts (MOS 2.4..3.8) and
    a high-quality near-human regime (MOS 4.1..4.65) where over-smoothed monotone TTS
    games UTMOS above 4.35 while losing in human blind listening to expressive speech.
    """
    systems = [
        {"name": "LowBitrate-Vocoder", "human_mos": 2.45, "utmos": 2.38, "ttsds2": 58.2},
        {"name": "Noisy-Clone", "human_mos": 3.05, "utmos": 3.12, "ttsds2": 66.4},
        {"name": "Fast-NonAR-Base", "human_mos": 3.55, "utmos": 3.68, "ttsds2": 73.1},
        {"name": "Clean-Neutral-TTS", "human_mos": 3.92, "utmos": 4.08, "ttsds2": 78.5},
        {"name": "OverSmooth-Monotone", "human_mos": 4.06, "utmos": 4.38, "ttsds2": 77.2},
        {"name": "Balanced-AR-TTS", "human_mos": 4.28, "utmos": 4.29, "ttsds2": 83.4},
        {"name": "Expressive-Natural", "human_mos": 4.48, "utmos": 4.24, "ttsds2": 87.9},
        {"name": "Human-Reference", "human_mos": 4.65, "utmos": 4.18, "ttsds2": 91.6},
    ]
    h_all = [s["human_mos"] for s in systems]
    u_all = [s["utmos"] for s in systems]
    t_all = [s["ttsds2"] for s in systems]

    # Top-4 near-human ceiling regime (indices 4..7)
    h_top = h_all[4:]
    u_top = u_all[4:]
    t_top = t_all[4:]

    # Linear calibration MSE vs. quadratic / isotonic-like piecewise calibration on full set
    u_arr = np.asarray(u_all, dtype=np.float64)
    h_arr = np.asarray(h_all, dtype=np.float64)
    slope, intercept = np.polyfit(u_arr, h_arr, 1)
    pred_linear = slope * u_arr + intercept
    rmse_linear_all = float(np.sqrt(np.mean((pred_linear - h_arr) ** 2)))
    rmse_linear_top4 = float(np.sqrt(np.mean((pred_linear[4:] - h_arr[4:]) ** 2)))

    return {
        "systems": systems,
        "full_utmos_spearman": spearman_rank_corr(u_all, h_all),
        "full_utmos_kendall": kendall_tau_a(u_all, h_all),
        "full_ttsds2_spearman": spearman_rank_corr(t_all, h_all),
        "top4_utmos_spearman": spearman_rank_corr(u_top, h_top),
        "top4_utmos_kendall": kendall_tau_a(u_top, h_top),
        "top4_ttsds2_spearman": spearman_rank_corr(t_top, h_top),
        "linear_cal_slope": float(slope),
        "linear_cal_intercept": float(intercept),
        "rmse_linear_all": rmse_linear_all,
        "rmse_linear_top4": rmse_linear_top4,
    }


def deaf_and_order_bias_audit(
    rng: np.random.Generator,
    *,
    n_pairs: int = 120,
    text_dominance_weight: float = 0.68,
    position_primacy_bias: float = 0.42,
) -> dict[str, float]:
    """Simulate DEAF (arXiv:2603.18048) acoustic blindness & AudioJudge (2507.12705) order bias.

    1. Conflict probe: acoustic ground truth favors A (+1.0) while text transcript favors B (-1.0).
       A text-dominant Audio-LLM judge follows text when w_text > 0.5.
    2. Pairwise order-bias probe: judge logit = true_delta + primacy_bias (first slot favored).
       Running both (A, B) and (B, A) exposes flip inconsistency and removes directional bias.
    """
    # Part 1: DEAF acoustic-vs-text conflict trials
    acoustic_cue = rng.normal(1.0, 0.55, size=n_pairs)  # true acoustic evidence for class 1
    text_cue = rng.normal(-1.0, 0.55, size=n_pairs)     # conflicting transcript cue for class 0
    judge_score = (1.0 - text_dominance_weight) * acoustic_cue + text_dominance_weight * text_cue
    acoustic_faithfulness = float(np.mean(judge_score > 0.0))
    text_hijack_rate = 1.0 - acoustic_faithfulness

    # Part 2: AudioJudge pairwise A/B position bias
    true_delta = rng.normal(0.0, 0.65, size=n_pairs)  # >0 means A truly better than B
    noise_ab = rng.normal(0.0, 0.15, size=n_pairs)
    noise_ba = rng.normal(0.0, 0.15, size=n_pairs)

    # Forward order (A first, B second): first slot gets +position_primacy_bias
    vote_ab = (true_delta + position_primacy_bias + noise_ab) > 0.0  # True => picks A
    # Swapped order (B first, A second): B gets +position_primacy_bias => A gets -position_primacy_bias
    vote_ba_picks_a = (true_delta - position_primacy_bias + noise_ba) > 0.0

    # One-way accuracy & first-slot win rate
    true_a_wins = true_delta > 0.0
    one_way_acc = float(np.mean(vote_ab == true_a_wins))
    one_way_first_slot_rate = float(np.mean(vote_ab))

    # Swapped consensus: keep consistent votes, mark flips as ties (0.5 credit / abstained)
    consistent = vote_ab == vote_ba_picks_a
    order_flip_rate = float(np.mean(~consistent))
    consensus_acc_on_decided = float(
        np.mean(vote_ab[consistent] == true_a_wins[consistent])
    ) if np.any(consistent) else 0.0
    # Unbiased directional rate on consistent subset
    consensus_a_rate = float(np.mean(vote_ab[consistent])) if np.any(consistent) else 0.5

    return {
        "acoustic_faithfulness": acoustic_faithfulness,
        "text_hijack_rate": text_hijack_rate,
        "one_way_acc": one_way_acc,
        "one_way_first_slot_rate": one_way_first_slot_rate,
        "order_flip_rate": order_flip_rate,
        "consensus_decided_rate": float(np.mean(consistent)),
        "consensus_acc_on_decided": consensus_acc_on_decided,
        "consensus_a_rate": consensus_a_rate,
    }


def pass_power_k(p_single: float, k: int) -> float:
    """Enterprise multi-trial reliability pass^k = p^k (Tau-Voice / Tau-bench convention)."""
    if not (0.0 <= p_single <= 1.0):
        raise ValueError("p_single must lie in [0, 1]")
    if k < 1:
        raise ValueError("k must be >= 1")
    return float(p_single**k)


def streaming_rtf_and_latency_audit(
    compute_ms: float,
    hop_ms: float,
    window_ms: float,
    lookahead_frames: int,
    *,
    concurrency: int = 1,
    contention_slope: float = 0.08,
) -> dict[str, Any]:
    """Red Line #3 audit: hop-normalized RTF vs. deceptive window-normalized RTF & lookahead.

    Strictly causal requires lookahead_frames == 0.
    True streaming RTF MUST divide per-hop compute time by the NEW audio hop duration H,
    not by the overlapping receptive-field window W (which under-reports RTF by W/H).
    """
    if hop_ms <= 0 or window_ms <= 0 or concurrency < 1:
        raise ValueError("hop_ms, window_ms must be > 0 and concurrency >= 1")
    eff_compute_ms = compute_ms * (1.0 + contention_slope * (concurrency - 1))
    rtf_hop = eff_compute_ms / hop_ms
    rtf_window_deceptive = eff_compute_ms / window_ms
    algo_latency_ms = hop_ms * (1 + lookahead_frames)
    ttfa_ms = algo_latency_ms + eff_compute_ms
    strictly_causal = lookahead_frames == 0
    realtime_safe = rtf_hop < 1.0
    return {
        "effective_compute_ms": float(eff_compute_ms),
        "rtf_hop": float(rtf_hop),
        "rtfx_hop": float(1.0 / rtf_hop) if rtf_hop > 0 else float("inf"),
        "rtf_window_deceptive": float(rtf_window_deceptive),
        "underreport_factor": float(window_ms / hop_ms),
        "algo_latency_ms": float(algo_latency_ms),
        "ttfa_ms": float(ttfa_ms),
        "strictly_causal": strictly_causal,
        "realtime_safe": realtime_safe,
        "deceptive_realtime_false_pass": (not realtime_safe) and (rtf_window_deceptive < 1.0),
    }


# ---------------------------------------------------------------------------
# 3. Bradley-Terry MLE Solver & Nonparametric Bootstrap 95% CI
# ---------------------------------------------------------------------------

def bradley_terry_elo(beta: np.ndarray, base: float = 1000.0, scale: float = 400.0) -> np.ndarray:
    """Convert natural-log Bradley-Terry strengths beta to Arena Elo ratings."""
    b = np.asarray(beta, dtype=np.float64)
    b = b - np.mean(b)
    return base + (scale / math.log(10.0)) * b


def bradley_terry_loglik_and_grad(
    beta: np.ndarray,
    win_matrix: np.ndarray,
    *,
    l2_reg: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Bradley-Terry log-likelihood, gradient, and Hessian.

    P(i > j) = sigmoid(beta_i - beta_j) = 1 / (1 + exp(-(beta_i - beta_j))).
    """
    b = np.asarray(beta, dtype=np.float64)
    w = np.asarray(win_matrix, dtype=np.float64)
    m = w.shape[0]
    n_mat = w + w.T
    diff = b[:, None] - b[None, :]
    # Numerically stable log-sigmoid: -log(1 + exp(-diff))
    log_p = -np.logaddexp(0.0, -diff)
    p = np.exp(log_p)
    np.fill_diagonal(p, 0.0)
    np.fill_diagonal(log_p, 0.0)

    ll = float(np.sum(w * log_p) - 0.5 * l2_reg * np.sum(b * b))

    obs_wins = np.sum(w, axis=1)
    exp_wins = np.sum(n_mat * p, axis=1)
    grad = obs_wins - exp_wins - l2_reg * b

    # Hessian of log-likelihood (negative semi-definite): H_ij = N_ij * p_ij * (1 - p_ij)
    v = n_mat * p * (1.0 - p)
    np.fill_diagonal(v, 0.0)
    hess = v.copy()
    np.fill_diagonal(hess, -np.sum(v, axis=1) - l2_reg)
    return ll, grad, hess


def fit_bradley_terry_mle(
    win_matrix: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-11,
    l2_reg: float = 0.0,
) -> dict[str, Any]:
    """Solve exact Bradley-Terry MLE with zero-sum constraint sum(beta) = 0 via damped Newton."""
    w = np.asarray(win_matrix, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("win_matrix must be square (M, M)")
    m = w.shape[0]
    beta = np.zeros(m, dtype=np.float64)
    ones_proj = np.ones((m, m), dtype=np.float64) / float(m)

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ll, grad, hess = bradley_terry_loglik_and_grad(beta, w, l2_reg=l2_reg)
        grad_centered = grad - np.mean(grad)
        if float(np.max(np.abs(grad_centered))) < tol:
            converged = True
            break
        # Negate Hessian to get positive-definite curvature + gauge-fix sum(delta)=0
        neg_h = -hess + ones_proj + 1e-12 * np.eye(m)
        step = np.linalg.solve(neg_h, grad_centered)
        step = step - np.mean(step)
        # Backtracking line search to guarantee monotone log-likelihood ascent
        alpha = 1.0
        while alpha > 1e-6:
            cand = beta + alpha * step
            cand = cand - np.mean(cand)
            ll_cand, _, _ = bradley_terry_loglik_and_grad(cand, w, l2_reg=l2_reg)
            if ll_cand >= ll - 1e-12:
                beta = cand
                break
            alpha *= 0.5
        else:
            beta = beta + alpha * step
            beta = beta - np.mean(beta)

    ll, grad, _ = bradley_terry_loglik_and_grad(beta, w, l2_reg=l2_reg)
    return {
        "beta": beta,
        "elo": bradley_terry_elo(beta),
        "log_likelihood": ll,
        "grad_inf_norm": float(np.max(np.abs(grad - np.mean(grad)))),
        "iterations": iters,
        "converged": converged,
    }


def bradley_terry_bootstrap_ci(
    comparisons: np.ndarray,
    n_models: int,
    *,
    n_boot: int = 200,
    seed: int = 2026,
    alpha: float = 0.05,
    l2_reg: float = 1e-4,
) -> dict[str, Any]:
    """Compute Bradley-Terry MLE Elo and nonparametric bootstrap (1 - alpha) CIs.

    Args:
        comparisons: integer array of shape (N_matches, 2) where each row is (winner_id, loser_id).
    """
    comp = np.asarray(comparisons, dtype=np.int64)
    if comp.ndim != 2 or comp.shape[1] != 2:
        raise ValueError("comparisons must have shape (N_matches, 2)")
    n_matches = comp.shape[0]

    def _to_win_matrix(rows: np.ndarray) -> np.ndarray:
        mat = np.zeros((n_models, n_models), dtype=np.float64)
        np.add.at(mat, (rows[:, 0], rows[:, 1]), 1.0)
        return mat

    base_mat = _to_win_matrix(comp)
    point = fit_bradley_terry_mle(base_mat, l2_reg=l2_reg)

    rng = np.random.default_rng(seed)
    boot_elos = np.zeros((n_boot, n_models), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_matches, size=n_matches)
        w_b = _to_win_matrix(comp[idx])
        boot_elos[b] = fit_bradley_terry_mle(w_b, l2_reg=l2_reg)["elo"]

    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    ci_lo = np.percentile(boot_elos, q_lo, axis=0)
    ci_hi = np.percentile(boot_elos, q_hi, axis=0)

    # Identify statistically separable vs overlapping pairs at (1 - alpha) CI
    order = np.argsort(-point["elo"])
    adjacent_separable = []
    for k in range(n_models - 1):
        hi_idx = int(order[k])
        lo_idx = int(order[k + 1])
        separated = bool(ci_lo[hi_idx] > ci_hi[lo_idx])
        adjacent_separable.append(
            {
                "rank_pair": (hi_idx, lo_idx),
                "elo_gap": float(point["elo"][hi_idx] - point["elo"][lo_idx]),
                "ci_separated": separated,
            }
        )

    return {
        "beta": point["beta"],
        "elo": point["elo"],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_width": ci_hi - ci_lo,
        "grad_inf_norm": point["grad_inf_norm"],
        "order": order,
        "adjacent_separable": adjacent_separable,
    }


# ---------------------------------------------------------------------------
# 4. PSD-Safe Fréchet Audio Distance & Unbiased FAD_inf Extrapolation
# ---------------------------------------------------------------------------

def compute_fad_psd_safe(
    emb_ref: np.ndarray,
    emb_gen: np.ndarray,
    *,
    return_diagnostics: bool = False,
) -> float | dict[str, Any]:
    """Compute PSD-safe Fréchet Audio Distance using symmetric eigendecomposition.

    FAD = ||mu_r - mu_g||_2^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r^{1/2} Sigma_g Sigma_r^{1/2})^{1/2})
    Eigenvalues are clamped at >= 0 to prevent spurious imaginary parts when n <= d
    or covariance matrices are near-singular (see Appendix C §21.3).
    """
    xr = np.asarray(emb_ref, dtype=np.float64)
    xg = np.asarray(emb_gen, dtype=np.float64)
    if xr.ndim == 1:
        xr = xr[:, None]
    if xg.ndim == 1:
        xg = xg[:, None]
    if xr.ndim != 2 or xg.ndim != 2 or xr.shape[0] < 1 or xg.shape[0] < 1:
        raise ValueError("emb_ref and emb_gen must be non-empty 1D or 2D arrays")
    if xr.shape[1] != xg.shape[1]:
        raise ValueError("emb_ref and emb_gen must have matching feature dimensions")
    dim = xr.shape[1]
    mu_r = np.mean(xr, axis=0)
    mu_g = np.mean(xg, axis=0)
    cov_r = (
        np.zeros((dim, dim), dtype=np.float64)
        if xr.shape[0] == 1
        else np.atleast_2d(np.cov(xr, rowvar=False, ddof=1)).astype(np.float64)
    )
    cov_g = (
        np.zeros((dim, dim), dtype=np.float64)
        if xg.shape[0] == 1
        else np.atleast_2d(np.cov(xg, rowvar=False, ddof=1)).astype(np.float64)
    )
    cov_r = 0.5 * (cov_r + cov_r.T)
    cov_g = 0.5 * (cov_g + cov_g.T)

    # Symmetric square root Sigma_r^{1/2}
    er, vr = np.linalg.eigh(cov_r)
    min_eig_r = float(np.min(er))
    sqrt_r = (vr * np.sqrt(np.maximum(er, 0.0))) @ vr.T

    # Symmetric product M = Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}
    m_sym = sqrt_r @ cov_g @ sqrt_r
    m_sym = 0.5 * (m_sym + m_sym.T)
    em = np.linalg.eigvalsh(m_sym)
    min_eig_m = float(np.min(em))
    tr_sqrt = float(np.sum(np.sqrt(np.maximum(em, 0.0))))

    diff = mu_r - mu_g
    fad = float(np.dot(diff, diff) + np.trace(cov_r) + np.trace(cov_g) - 2.0 * tr_sqrt)
    fad = max(fad, 0.0)

    if not return_diagnostics:
        return fad

    # Also evaluate naive unsymmetric product eigenvalues for numerical-trap comparison
    naive_eigs = np.linalg.eigvals(cov_r @ cov_g)
    naive_max_imag = float(np.max(np.abs(np.imag(naive_eigs))))
    naive_min_real = float(np.min(np.real(naive_eigs)))
    return {
        "fad": fad,
        "min_eig_cov_r": min_eig_r,
        "min_eig_sym_prod": min_eig_m,
        "naive_max_imag": naive_max_imag,
        "naive_min_real": naive_min_real,
    }


def fad_inf_extrapolation(
    emb_ref: np.ndarray,
    emb_gen: np.ndarray,
    sample_sizes: Sequence[int],
    rng: np.random.Generator,
    *,
    n_repeats: int = 8,
) -> dict[str, Any]:
    """Unbiased FAD_inf estimation via linear regression of FAD(n) against 1/n -> 0 (fadtk)."""
    xr = np.asarray(emb_ref, dtype=np.float64)
    xg = np.asarray(emb_gen, dtype=np.float64)
    n_avail = min(xr.shape[0], xg.shape[0])

    means_by_n: list[float] = []
    valid_ns: list[int] = []
    for n in sample_sizes:
        if n > n_avail:
            raise ValueError(f"Requested subsample n={n} exceeds available embeddings {n_avail}")
        vals = []
        for _ in range(n_repeats):
            ir = rng.choice(xr.shape[0], size=n, replace=False)
            ig = rng.choice(xg.shape[0], size=n, replace=False)
            vals.append(float(compute_fad_psd_safe(xr[ir], xg[ig])))
        valid_ns.append(int(n))
        means_by_n.append(float(np.mean(vals)))

    inv_n = 1.0 / np.asarray(valid_ns, dtype=np.float64)
    y = np.asarray(means_by_n, dtype=np.float64)
    slope, intercept = np.polyfit(inv_n, y, 1)
    y_hat = slope * inv_n + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        "sample_sizes": valid_ns,
        "fad_by_n": means_by_n,
        "fad_inf": float(max(intercept, 0.0)),
        "bias_slope_c": float(slope),
        "r2_linear_fit": float(r2),
    }


# ---------------------------------------------------------------------------
# 5. Four-Layer Open-Source License Compatibility Gate Evaluator
# ---------------------------------------------------------------------------

DEFAULT_LICENSE_CATALOG: dict[str, dict[str, Any]] = {
    "Qwen2.5-Omni-7B": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Qwen2.5-Omni-3B": {
        "code": "Apache-2.0",
        "weight": "Qwen-Research-NC",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Qwen3-Omni-30B-A3B": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Voxtral-Mini-Realtime": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Voxtral-4B-TTS": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "F5-TTS": {
        "code": "MIT",
        "weight": "CC-BY-NC-4.0",
        "data": "Emilia-CC-BY-NC-4.0",
        "dep": "None",
    },
    "Qwen3-TTS-12Hz": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Kokoro-82M": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Permissive-Synthetic",
        "dep": "None",
    },
    "livekit-turn-detector": {
        "code": "Apache-2.0",
        "weight": "LiveKit-Agents-Only",
        "data": "Clean-Commercial",
        "dep": "LiveKit-Framework-Lock",
    },
    "pipecat-smart-turn-v3": {
        "code": "BSD-2-Clause",
        "weight": "BSD-2-Clause",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "TEN-VAD": {
        "code": "Apache-2.0+NoCompete-NoEdge",
        "weight": "Apache-2.0+NoCompete-NoEdge",
        "data": "Clean-Commercial",
        "dep": "Agora-Restriction",
    },
    "silero-vad": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "LivePortrait": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "InsightFace-NC",
    },
    "AudioSeal": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Parakeet-TDT-0.6B-v2": {
        "code": "Apache-2.0",
        "weight": "CC-BY-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    # Legacy offline Sortformer v1 checkpoint (CC-BY-NC-4.0, L04); commercial deployments
    # should use NeMo-Streaming-Sortformer-v2 (CC-BY-4.0) or v2.1 (NVIDIA Open Model License).
    "NeMo-Sortformer-v1-Legacy": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    # Backward-compatible alias for legacy offline Sortformer v1 (used by E13-10).
    "NeMo-Sortformer": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Streaming-Sortformer-v2": {
        "code": "Apache-2.0",
        "weight": "CC-BY-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Streaming-Sortformer-v2.1": {
        "code": "Apache-2.0",
        "weight": "NVIDIA-Open-Model-License",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Plachtaa/seed-vc": {
        "code": "GPL-3.0",
        "weight": "GPL-3.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Baichuan-Omni-1.5": {
        "code": "Apache-2.0",
        "weight": "Baichuan-Community-1M-DAU",
        "data": "Clean-Commercial",
        "dep": "Written-Commercial-Approval",
    },
    "LTX-2": {
        "code": "Apache-2.0",
        "weight": "Community-Cap-10M-ARR",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Gemma-3n": {
        "code": "Apache-2.0",
        "weight": "Gemma-Terms-AUP",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Gemma-4": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
}

_NON_COMMERCIAL_RE = re.compile(
    r"(?<![A-Za-z0-9])(NC|NonCommercial|Non-Commercial|Research-Only|Academic-Only)(?![A-Za-z0-9])"
)
_STRONG_COPYLEFT_RE = re.compile(
    r"(?<![A-Za-z0-9-])(GPL-3\.0|GPL-2\.0|AGPL-3\.0)(?![A-Za-z0-9-])"
)
_VERIFIED_PERMISSIVE_TAGS = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "NCSA",
        "CC0-1.0",
        "MPL-2.0",
        "Unlicense",
        "Clean-Commercial",
        "Permissive-Synthetic",
        "None",
    }
)


def _audit_single_layer(
    layer_name: str,
    tag: str,
    policy: dict[str, Any],
) -> tuple[str, str]:
    """Return (verdict, reason) in {'PASS', 'WARN', 'BLOCK'} for one license layer.

    Fails CLOSED under commercial policy on unknown or unverified license tags,
    and uses token-boundary matching for non-commercial markers so OSI-approved
    licenses like 'NCSA' are not falsely blocked.
    """
    commercial = bool(policy.get("commercial", True))
    on_device = bool(policy.get("on_device_edge", False))
    framework = str(policy.get("framework", "custom")).lower()
    arr_usd = float(policy.get("revenue_arr_usd", 0.0))
    allow_aup = bool(policy.get("allow_custom_aup", True))

    if commercial and _NON_COMMERCIAL_RE.search(tag):
        return "BLOCK", f"{layer_name}={tag} prohibits commercial deployment"

    if _STRONG_COPYLEFT_RE.search(tag):
        if commercial and not bool(policy.get("allow_strong_copyleft", False)):
            return "BLOCK", f"{layer_name}={tag} triggers strong-copyleft share-alike obligations"
        return "WARN", f"{layer_name}={tag} requires strong-copyleft source disclosure compliance"

    if "Baichuan-Community-1M-DAU" in tag or "Written-Commercial-Approval" in tag:
        dau = float(policy.get("dau", 0.0))
        if commercial and (dau >= 1_000_000.0 or not bool(policy.get("baichuan_written_license", False))):
            return "BLOCK", f"{layer_name}={tag} requires <1M DAU and formal written commercial approval"
        return "WARN", f"{layer_name}={tag} requires Baichuan Community DAU (<1M) & written-license tracking"

    if "NVIDIA-Open-Model-License" in tag:
        if not allow_aup:
            return "BLOCK", f"{layer_name}={tag} rejected by strict OSI-only policy"
        return "WARN", f"{layer_name}={tag} commercial OK under NVIDIA Open Model License terms"

    if "LiveKit-Agents-Only" in tag or "LiveKit-Framework-Lock" in tag:
        if framework != "livekit":
            return "BLOCK", f"{layer_name}={tag} restricted exclusively to LiveKit Agents"
        return "WARN", f"{layer_name}={tag} locked to LiveKit Agents runtime"

    if "NoCompete-NoEdge" in tag or "Agora-Restriction" in tag:
        if on_device:
            return "BLOCK", f"{layer_name}={tag} prohibits end-user device deployment"
        if commercial:
            return "BLOCK", f"{layer_name}={tag} carries non-OSI anti-compete restrictions"

    if "Community-Cap-10M-ARR" in tag:
        if commercial and arr_usd >= 10_000_000.0:
            return "BLOCK", f"{layer_name}={tag} exceeded ($10M ARR cap)"
        if commercial:
            return "WARN", f"{layer_name}={tag} requires revenue tracking (<$10M ARR)"

    if "Gemma-Terms-AUP" in tag:
        if not allow_aup:
            return "BLOCK", f"{layer_name}={tag} rejected by strict OSI-only policy"
        return "WARN", f"{layer_name}={tag} requires custom AUP compliance"

    if "CC-BY-4.0" in tag:
        return "WARN", f"{layer_name}={tag} requires commercial attribution notice"

    if tag in _VERIFIED_PERMISSIVE_TAGS:
        return "PASS", "Permissive / cleared"

    if commercial:
        return "BLOCK", f"{layer_name}={tag} is unknown or unverified for commercial deployment"
    return "WARN", f"{layer_name}={tag} is unknown or unverified (manual legal review required)"


def evaluate_four_layer_license(
    components: Sequence[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a multi-component stack across Code x Weights x Data x Embedded Deps.

    Implements strictest-layer propagation (single BLOCK on any layer blocks release).
    Each component dict may pass explicit {'name', 'code', 'weight', 'data', 'dep'}
    or look up defaults by 'name' from DEFAULT_LICENSE_CATALOG.
    """
    severity_rank = {"PASS": 0, "WARN": 1, "BLOCK": 2}
    inv_rank = {0: "PASS", 1: "WARN", 2: "BLOCK"}

    component_reports: list[dict[str, Any]] = []
    blockers: list[str] = []
    warnings: list[str] = []
    overall_rank = 0

    for item in components:
        name = str(item["name"])
        base = DEFAULT_LICENSE_CATALOG.get(name, {})
        layers = {
            "code": str(item.get("code", base.get("code", "Unknown"))),
            "weight": str(item.get("weight", base.get("weight", "Unknown"))),
            "data": str(item.get("data", base.get("data", "Unknown"))),
            "dep": str(item.get("dep", base.get("dep", "None"))),
        }
        layer_verdicts: dict[str, dict[str, str]] = {}
        comp_rank = 0
        for lname, ltag in layers.items():
            verdict, reason = _audit_single_layer(lname, ltag, policy)
            layer_verdicts[lname] = {"license": ltag, "verdict": verdict, "reason": reason}
            r = severity_rank[verdict]
            comp_rank = max(comp_rank, r)
            if verdict == "BLOCK":
                blockers.append(f"{name}: {reason}")
            elif verdict == "WARN":
                warnings.append(f"{name}: {reason}")
        overall_rank = max(overall_rank, comp_rank)
        component_reports.append(
            {
                "name": name,
                "verdict": inv_rank[comp_rank],
                "layers": layer_verdicts,
            }
        )

    return {
        "overall_verdict": inv_rank[overall_rank],
        "shippable": overall_rank < 2,
        "n_components": len(component_reports),
        "n_blockers": len(blockers),
        "n_warnings": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "components": component_reports,
    }


# ---------------------------------------------------------------------------
# 6. Hard-Constraint Pareto Frontier Selector & 4 Engineering Scenarios
# ---------------------------------------------------------------------------

def pareto_frontier_select(
    candidates: Sequence[dict[str, Any]],
    constraints: dict[str, Any],
    objectives: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Two-stage engineering selector: hard-constraint gating -> Pareto non-dominated sort.

    Args:
        candidates: list of candidate system dicts.
        constraints: dict with optional keys:
            - max_<field>: upper bound (candidate[field] <= bound)
            - min_<field>: lower bound (candidate[field] >= bound)
            - require_<field>: exact boolean match (bool(candidate[field]) == val)
        objectives: list of (field_name, direction) where direction is 'min' or 'max'.
    """
    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for cand in candidates:
        reasons: list[str] = []
        for ckey, cval in constraints.items():
            if ckey.startswith("max_"):
                field = ckey[4:]
                if float(cand[field]) > float(cval):
                    reasons.append(f"{field}={cand[field]} > max {cval}")
            elif ckey.startswith("min_"):
                field = ckey[4:]
                if float(cand[field]) < float(cval):
                    reasons.append(f"{field}={cand[field]} < min {cval}")
            elif ckey.startswith("require_"):
                field = ckey[8:]
                if bool(cand[field]) != bool(cval):
                    reasons.append(f"{field}={cand[field]} != required {cval}")
            else:
                raise ValueError(f"Unknown constraint key: {ckey}")
        if reasons:
            rejected.append({"name": cand["name"], "reasons": reasons})
        else:
            feasible.append(cand)

    # Exact Pareto non-dominated sorting over feasible set
    pareto_optimal: list[dict[str, Any]] = []
    dominated_by: dict[str, list[str]] = {}

    def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        strictly_better = False
        for field, direction in objectives:
            va = float(a[field])
            vb = float(b[field])
            if direction == "min":
                if va > vb:
                    return False
                if va < vb:
                    strictly_better = True
            elif direction == "max":
                if va < vb:
                    return False
                if va > vb:
                    strictly_better = True
            else:
                raise ValueError(f"Objective direction must be 'min' or 'max', got {direction}")
        return strictly_better

    for cand in feasible:
        doms = [other["name"] for other in feasible if other["name"] != cand["name"] and _dominates(other, cand)]
        if doms:
            dominated_by[cand["name"]] = doms
        else:
            pareto_optimal.append(cand)

    return {
        "n_total": len(candidates),
        "n_feasible": len(feasible),
        "n_rejected": len(rejected),
        "n_pareto": len(pareto_optimal),
        "feasible_names": [c["name"] for c in feasible],
        "pareto_names": [c["name"] for c in pareto_optimal],
        "pareto_optimal": pareto_optimal,
        "rejected": rejected,
        "dominated_by": dominated_by,
    }


def build_selection_scenarios() -> dict[str, dict[str, Any]]:
    """Four verified 2026-12 engineering scenarios for hard-constraint Pareto selection."""
    return {
        "S1_sub300ms_support_agent": {
            "description": "Sub-300 ms / low-latency Customer Support Voice Agent (commercial)",
            "constraints": {
                "require_commercial_ok": True,
                "max_ttfa_ms": 400.0,
                "max_cost_per_min": 0.08,
                "min_task_score": 70.0,
            },
            "objectives": [("ttfa_ms", "min"), ("cost_per_min", "min"), ("task_score", "max")],
            "candidates": [
                {"name": "gemini-4-live", "commercial_ok": True, "ttfa_ms": 390.0, "cost_per_min": 0.023, "task_score": 79.6},
                {"name": "gpt-live-1.1", "commercial_ok": True, "ttfa_ms": 320.0, "cost_per_min": 0.050, "task_score": 81.7},
                {"name": "gpt-realtime-2.1-uncached", "commercial_ok": True, "ttfa_ms": 340.0, "cost_per_min": 0.152, "task_score": 76.0},
                {"name": "SelfHost-vLLM-Omni-FP8", "commercial_ok": True, "ttfa_ms": 234.0, "cost_per_min": 0.006, "task_score": 74.0},
                {"name": "Cascaded-PSTN-Standard", "commercial_ok": True, "ttfa_ms": 580.0, "cost_per_min": 0.040, "task_score": 78.0},
                {"name": "Freeze-Omni-Local", "commercial_ok": False, "ttfa_ms": 280.0, "cost_per_min": 0.010, "task_score": 68.0},
            ],
        },
        "S2_offline_mobile_edge": {
            "description": "Offline Mobile Edge Assistant (<= 3.0 GiB RAM, zero cloud)",
            "constraints": {
                "require_commercial_ok": True,
                "require_offline": True,
                "max_ram_gib": 3.0,
                "max_chunk_ms": 100.0,
            },
            "objectives": [("ram_gib", "min"), ("chunk_ms", "min"), ("quality_score", "max")],
            "candidates": [
                {"name": "Gemma-3n-E2B-LiteRT", "commercial_ok": True, "offline": True, "ram_gib": 2.0, "chunk_ms": 49.0, "quality_score": 82.0},
                {"name": "Gemma-4-Edge-INT4", "commercial_ok": True, "offline": True, "ram_gib": 2.6, "chunk_ms": 55.0, "quality_score": 86.0},
                {"name": "Sherpa-Parakeet+Kokoro82M", "commercial_ok": True, "offline": True, "ram_gib": 0.9, "chunk_ms": 28.0, "quality_score": 78.0},
                {"name": "MiniCPM-o-4.5-Q4", "commercial_ok": True, "offline": True, "ram_gib": 6.5, "chunk_ms": 85.0, "quality_score": 89.0},
                {"name": "Qwen2.5-Omni-3B-Mobile", "commercial_ok": False, "offline": True, "ram_gib": 2.4, "chunk_ms": 60.0, "quality_score": 80.0},
                {"name": "Cloud-Gemini-Live", "commercial_ok": True, "offline": False, "ram_gib": 0.1, "chunk_ms": 390.0, "quality_score": 92.0},
            ],
        },
        "S3_studio_multilingual_tts": {
            "description": "Studio Zero-Shot Multilingual Commercial TTS (Seed-TTS-Eval verified)",
            "constraints": {
                "require_commercial_ok": True,
                "max_en_wer": 2.20,
                "max_zh_cer": 1.30,
            },
            "objectives": [("en_wer", "min"), ("zh_cer", "min"), ("ttfa_ms", "min")],
            "candidates": [
                {"name": "Qwen3-TTS-12Hz-1.7B", "commercial_ok": True, "en_wer": 1.24, "zh_cer": 0.77, "ttfa_ms": 97.0},
                {"name": "CosyVoice-3-RL", "commercial_ok": True, "en_wer": 1.45, "zh_cer": 0.71, "ttfa_ms": 150.0},
                {"name": "VoxCPM2-48kHz", "commercial_ok": True, "en_wer": 1.84, "zh_cer": 0.97, "ttfa_ms": 180.0},
                {"name": "F5-TTS-Emilia", "commercial_ok": False, "en_wer": 1.83, "zh_cer": 1.56, "ttfa_ms": 320.0},
                {"name": "Voxtral-4B-TTS", "commercial_ok": False, "en_wer": 1.60, "zh_cer": 1.10, "ttfa_ms": 140.0},
                {"name": "CosyVoice-2", "commercial_ok": True, "en_wer": 2.57, "zh_cer": 1.45, "ttfa_ms": 150.0},
            ],
        },
        "S4_private_enterprise_meeting_asr": {
            "description": "Privacy-Sensitive Enterprise Meeting ASR + Diarization (On-Premise, Commercial OK)",
            "constraints": {
                "require_commercial_ok": True,
                "require_on_prem": True,
                "max_open_asr_wer": 7.50,
            },
            "objectives": [("open_asr_wer", "min"), ("rtfx", "max")],
            "candidates": [
                {"name": "Qwen3-ASR-1.7B+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 5.59, "rtfx": 320.0},
                {"name": "Canary-Qwen-2.5B+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 5.63, "rtfx": 418.28},
                {"name": "Parakeet-TDT-0.6B-v2+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 6.05, "rtfx": 3386.02},
                {"name": "Whisper-large-v3+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 7.44, "rtfx": 145.51},
                # Legacy offline Sortformer v1 (CC-BY-NC-4.0, L04); Streaming Sortformer v2/v2.1 are commercial OK
                {"name": "Parakeet-v2+Sortformer-NC", "commercial_ok": False, "on_prem": True, "open_asr_wer": 6.05, "rtfx": 2800.0},
                {"name": "GPT-4o-Transcribe-Cloud", "commercial_ok": True, "on_prem": False, "open_asr_wer": 5.80, "rtfx": 500.0},
            ],
        },
    }
