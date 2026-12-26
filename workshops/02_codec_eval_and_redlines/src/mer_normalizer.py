"""Workshop 2: Pinned bilateral bilingual normalizer & MER/CER/WER token diff engine.

Applies an identical, version-pinned normalization pipeline to both reference
and hypothesis strings so benchmark comparisons cannot drift across runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Sequence
import unicodedata

CONTRACTIONS: dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "it's": "it is",
    "that's": "that is",
    "i'm": "i am",
    "we're": "we are",
    "they're": "they are",
    "you're": "you are",
}

_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff\s']", re.UNICODE)
_BILINGUAL_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")
_CHAR_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]")


@dataclass(frozen=True)
class PinnedBilingualNormalizer:
    """Version-pinned bilateral normalizer for Mandarin + English code-switched text."""

    normalizer_id: str = "omni-bilingual-norm-v1.0"
    expand_contractions: bool = True

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "id": self.normalizer_id,
                "expand_contractions": self.expand_contractions,
                "contractions": sorted(CONTRACTIONS.items()),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def normalize(self, text: str) -> str:
        norm = unicodedata.normalize("NFKC", text).lower()
        norm = norm.replace("\u2019", "'").replace("\u2018", "'")
        if self.expand_contractions:
            for k, v in CONTRACTIONS.items():
                norm = re.sub(rf"\b{re.escape(k)}\b", v, norm)
        norm = _PUNCT_RE.sub(" ", norm)
        norm = norm.replace("'", " ")
        return re.sub(r"\s+", " ", norm).strip()

    def tokenize_mer(self, text: str) -> list[str]:
        """CJK characters split individually; Latin/digit words preserved intact."""
        return _BILINGUAL_TOK_RE.findall(self.normalize(text))

    def tokenize_cer(self, text: str) -> list[str]:
        """Character-level tokenization ignoring whitespace."""
        return _CHAR_TOK_RE.findall(self.normalize(text))

    def tokenize_wer(self, text: str) -> list[str]:
        """Whitespace/word tokenization (CJK runs separated into words only by spaces)."""
        cleaned = self.normalize(text)
        return cleaned.split() if cleaned else []


def align_tokens(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> dict[str, Any]:
    """Exact Levenshtein DP with backtrace returning edit counts and per-token diff."""
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    op = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
        op[i][0] = "DEL"
    for j in range(1, n + 1):
        dp[0][j] = j
        op[0][j] = "INS"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            best = dp[i - 1][j - 1] + sub_cost
            best_op = "EQ" if sub_cost == 0 else "SUB"
            if dp[i - 1][j] + 1 < best:
                best = dp[i - 1][j] + 1
                best_op = "DEL"
            if dp[i][j - 1] + 1 < best:
                best = dp[i][j - 1] + 1
                best_op = "INS"
            dp[i][j] = best
            op[i][j] = best_op

    diff: list[dict[str, str | None]] = []
    i, j = m, n
    hits = subs = dels = ins = 0
    while i > 0 or j > 0:
        cur = op[i][j]
        if cur == "EQ":
            diff.append({"op": "EQ", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            hits += 1
            i -= 1
            j -= 1
        elif cur == "SUB":
            diff.append({"op": "SUB", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            subs += 1
            i -= 1
            j -= 1
        elif cur == "DEL":
            diff.append({"op": "DEL", "ref": ref_tokens[i - 1], "hyp": None})
            dels += 1
            i -= 1
        else:
            diff.append({"op": "INS", "ref": None, "hyp": hyp_tokens[j - 1]})
            ins += 1
            j -= 1
    diff.reverse()
    return {
        "edits": dp[m][n],
        "ref_len": m,
        "hyp_len": n,
        "hits": hits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "diff": diff,
    }


def evaluate_bilingual_corpus(
    pairs: Sequence[tuple[str, str]],
    normalizer: PinnedBilingualNormalizer | None = None,
) -> dict[str, Any]:
    """Compute pinned bilateral MER, CER, WER and per-utterance token diffs."""
    norm = normalizer or PinnedBilingualNormalizer()
    totals = {
        "mer": {"edits": 0, "ref": 0, "sub": 0, "del": 0, "ins": 0},
        "cer": {"edits": 0, "ref": 0, "sub": 0, "del": 0, "ins": 0},
        "wer": {"edits": 0, "ref": 0, "sub": 0, "del": 0, "ins": 0},
    }
    utterances: list[dict[str, Any]] = []

    for idx, (ref_text, hyp_text) in enumerate(pairs):
        mer_align = align_tokens(norm.tokenize_mer(ref_text), norm.tokenize_mer(hyp_text))
        cer_align = align_tokens(norm.tokenize_cer(ref_text), norm.tokenize_cer(hyp_text))
        wer_align = align_tokens(norm.tokenize_wer(ref_text), norm.tokenize_wer(hyp_text))

        for key, al in (("mer", mer_align), ("cer", cer_align), ("wer", wer_align)):
            totals[key]["edits"] += al["edits"]
            totals[key]["ref"] += al["ref_len"]
            totals[key]["sub"] += al["substitutions"]
            totals[key]["del"] += al["deletions"]
            totals[key]["ins"] += al["insertions"]

        utterances.append(
            {
                "index": idx,
                "ref_norm": norm.normalize(ref_text),
                "hyp_norm": norm.normalize(hyp_text),
                "mer": round(mer_align["edits"] / max(1, mer_align["ref_len"]), 4),
                "mer_diff": mer_align["diff"],
            }
        )

    def _rate(key: str) -> float | None:
        r = totals[key]["ref"]
        return (totals[key]["edits"] / float(r)) if r > 0 else None

    return {
        "normalizer_id": norm.normalizer_id,
        "normalizer_fingerprint": norm.fingerprint,
        "pinned_normalizer": True,
        "mer": _rate("mer"),
        "cer": _rate("cer"),
        "wer": _rate("wer"),
        "totals": totals,
        "utterances": utterances,
    }


if __name__ == "__main__":
    sample_pairs = [
        ("请帮我查一下 order 42 的状态，don't delay！", "请帮我查一下 older 42 的装态, do not delay"),
        ("开启 prefix cache 降低延迟。", "开启 pre fix cache 降低延迟"),
    ]
    print(json.dumps(evaluate_bilingual_corpus(sample_pairs), indent=2, ensure_ascii=False))
