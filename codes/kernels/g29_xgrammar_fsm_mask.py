"""G29 (Ch21): xgrammar Offline-CI / Online-CD Dual-Set FSM Constrained Decoding
& Barge-In ``played_ms`` Word Coverage Truncation.

Demonstrates two core Voice Agent structured-control mechanisms:
1. ``xgrammar`` adaptive token mask cache:
   - Offline Context-Independent (CI) ``uint32`` bitmask precomputed once per FSM state.
   - Online Context-Dependent (CD) narrow token check evaluated at decode time only
     for stack/context-sensitive tokens (e.g., preventing duplicate JSON keys or
     premature object closure).
   - Guarantees 100% syntactically valid JSON even under adversarial random logits.
2. Acoustic barge-in context truncation (``truncate_by_played_ms``):
   - Given word-level playback timestamps ``[(word, start_ms, end_ms), ...]`` and
     actual loudspeaker playback cursor ``played_ms``, keeps word ``w`` iff
     played coverage ``cov(w) >= theta_cov`` (default ``0.5``), accurately truncating
     unplayed tail words.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import json
from typing import Callable, Sequence
import numpy as np


# Compact Voice Agent JSON tool-call vocabulary (including illegal distractor tokens).
AGENT_JSON_VOCAB: tuple[str, ...] = (
    "{",          # 0  open object
    "}",          # 1  close object (CD: only legal after at least one key-value pair)
    ":",          # 2  colon
    ",",          # 3  comma (CD: only legal if unused keys remain)
    '"action"',   # 4  key (CD: disallow duplicate key)
    '"target"',   # 5  key (CD: disallow duplicate key)
    '"confirm"',  # 6  key (CD: disallow duplicate key)
    '"volume"',   # 7  key (CD: disallow duplicate key)
    '"play"',     # 8  string value
    '"pause"',    # 9  string value
    '"music"',    # 10 string value
    '"lamp"',     # 11 string value
    "true",       # 12 bool value
    "false",      # 13 bool value
    "50",         # 14 int value
    "80",         # 15 int value
    "<EOS>",      # 16 end of JSON
    # Adversarial / malformed distractors (must NEVER be sampled):
    "}}",         # 17
    ",}",         # 18
    "::",         # 19
    "invalid",    # 20
    "[",          # 21
    "]",          # 22
    '"unterminated',  # 23
)

KEY_TOKEN_IDS: tuple[int, ...] = (4, 5, 6, 7)
VAL_TOKEN_IDS: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15)


def pack_bitmask(allowed_mask: np.ndarray) -> np.ndarray:
    """Pack a 1D boolean token mask into ``uint32`` words (32 tokens per word)."""
    m = np.asarray(allowed_mask, dtype=np.uint8)
    n_words = (m.size + 31) // 32
    pad = n_words * 32 - m.size
    if pad:
        m = np.pad(m, (0, pad), mode="constant", constant_values=0)
    packed_bytes = np.packbits(m, bitorder="little")
    return packed_bytes.view(np.uint32).copy()


def unpack_bitmask(bitmask_words: np.ndarray, vocab_size: int) -> np.ndarray:
    """Unpack ``uint32`` bitmask words back to a boolean array of length ``vocab_size``."""
    words = np.ascontiguousarray(bitmask_words, dtype=np.uint32)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:vocab_size].astype(bool)


def build_agent_json_grammar_tables() -> tuple[dict[str, np.ndarray], dict[str, tuple[int, ...]]]:
    """Precompute offline CI ``uint32`` bitmasks and small CD candidate lists per FSM state.

    States:
    - ``START``: CI allows ``{`` only; CD empty.
    - ``EXPECT_KEY``: CI empty; CD checks only the 4 key tokens (no duplicates).
    - ``EXPECT_COLON``: CI allows ``:`` only; CD empty.
    - ``EXPECT_VAL``: CI allows all typed JSON value tokens; CD empty.
    - ``AFTER_VAL``: CI empty; CD checks ``}`` and ``,`` (``}`` allowed when >=1 pair,
      ``,`` allowed only if unused keys remain).
    - ``DONE``: CI allows ``<EOS>`` only; CD empty.
    """
    v = len(AGENT_JSON_VOCAB)

    def _ci_words(ids: Sequence[int]) -> np.ndarray:
        mask = np.zeros(v, dtype=bool)
        for i in ids:
            mask[int(i)] = True
        return pack_bitmask(mask)

    ci_tables: dict[str, np.ndarray] = {
        "START": _ci_words([0]),
        "EXPECT_KEY": _ci_words([]),
        "EXPECT_COLON": _ci_words([2]),
        "EXPECT_VAL": _ci_words(VAL_TOKEN_IDS),
        "AFTER_VAL": _ci_words([]),
        "DONE": _ci_words([16]),
    }
    cd_tables: dict[str, tuple[int, ...]] = {
        "START": (),
        "EXPECT_KEY": KEY_TOKEN_IDS,
        "EXPECT_COLON": (),
        "EXPECT_VAL": (),
        "AFTER_VAL": (1, 3),
        "DONE": (),
    }
    return ci_tables, cd_tables


def default_cd_checker(token_id: int, fsm_state: str, context: dict[str, object]) -> bool:
    """Online Context-Dependent (CD) token predicate evaluated only on CD candidates."""
    used_keys = set(context.get("used_keys", ()))
    min_fields = int(context.get("min_fields", 1))
    if fsm_state == "EXPECT_KEY":
        return token_id in KEY_TOKEN_IDS and token_id not in used_keys
    if fsm_state == "AFTER_VAL":
        if token_id == 1:  # '}'
            return len(used_keys) >= min_fields
        if token_id == 3:  # ','
            return len(used_keys) < len(KEY_TOKEN_IDS)
    return False


def advance_json_fsm(fsm_state: str, token_id: int, context: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Advance the JSON FSM state and mutable context copy by one emitted token."""
    used_keys = set(context.get("used_keys", ()))
    next_ctx = {**context, "used_keys": used_keys}
    if fsm_state == "START" and token_id == 0:
        return "EXPECT_KEY", next_ctx
    if fsm_state == "EXPECT_KEY" and token_id in KEY_TOKEN_IDS:
        used_keys.add(token_id)
        return "EXPECT_COLON", next_ctx
    if fsm_state == "EXPECT_COLON" and token_id == 2:
        return "EXPECT_VAL", next_ctx
    if fsm_state == "EXPECT_VAL" and token_id in VAL_TOKEN_IDS:
        return "AFTER_VAL", next_ctx
    if fsm_state == "AFTER_VAL":
        if token_id == 3:
            return "EXPECT_KEY", next_ctx
        if token_id == 1:
            return "DONE", next_ctx
    if fsm_state == "DONE" and token_id == 16:
        return "END", next_ctx
    raise ValueError(f"illegal transition: state={fsm_state}, token_id={token_id}")


def xgrammar_bitmask_step(
    logits: np.ndarray,
    fsm_state: str,
    ci_bitmask: np.ndarray,
    cd_token_ids: Sequence[int] = (),
    cd_checker: Callable[[int, str, dict[str, object]], bool] | None = None,
    context: dict[str, object] | None = None,
) -> dict[str, object]:
    """Apply xgrammar offline-CI + online-CD dual-set bitmasking to raw next-token logits.

    - Unpacks the precomputed offline CI ``uint32`` bitmask in O(V/32).
    - Evaluates ``cd_checker`` ONLY on ``cd_token_ids`` online.
    - Sets disallowed logits to ``-np.inf`` and computes exact finite probabilities.
    """
    raw = np.asarray(logits, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("logits must be a non-empty 1D array")
    vocab_size = raw.size
    ctx = {} if context is None else context

    ci_mask = unpack_bitmask(ci_bitmask, vocab_size)
    allowed_mask = ci_mask.copy()
    cd_checked = 0
    cd_allowed = 0
    if cd_token_ids:
        checker = default_cd_checker if cd_checker is None else cd_checker
        for tid in cd_token_ids:
            cd_checked += 1
            if checker(int(tid), fsm_state, ctx):
                allowed_mask[int(tid)] = True
                cd_allowed += 1

    allowed_idx = np.flatnonzero(allowed_mask)
    if allowed_idx.size == 0:
        raise ValueError(f"grammar deadlock: no legal tokens in state {fsm_state}")

    combined_bitmask = ci_bitmask.copy() if cd_allowed == 0 else pack_bitmask(allowed_mask)
    masked_logits = np.full(vocab_size, -np.inf, dtype=np.float64)
    allowed_raw = raw[allowed_idx]
    masked_logits[allowed_idx] = allowed_raw

    # Numerically stable softmax computed directly on allowed indices (zero NaN/warning).
    exp_allowed = np.exp(allowed_raw - float(np.max(allowed_raw)))
    probs = np.zeros(vocab_size, dtype=np.float64)
    probs[allowed_idx] = exp_allowed / float(np.sum(exp_allowed))

    return {
        "masked_logits": masked_logits,
        "probs": probs,
        "allowed_mask": allowed_mask,
        "combined_bitmask": combined_bitmask,
        "ci_allowed_count": int(allowed_idx.size - cd_allowed) if cd_allowed == 0 else int(np.count_nonzero(ci_mask)),
        "cd_checked_count": int(cd_checked),
        "cd_allowed_count": int(cd_allowed),
        "vocab_size": int(vocab_size),
    }


_DEFAULT_GRAMMAR_CACHE: tuple[dict[str, np.ndarray], dict[str, tuple[int, ...]]] | None = None


def _get_default_grammar_tables() -> tuple[dict[str, np.ndarray], dict[str, tuple[int, ...]]]:
    global _DEFAULT_GRAMMAR_CACHE
    if _DEFAULT_GRAMMAR_CACHE is None:
        _DEFAULT_GRAMMAR_CACHE = build_agent_json_grammar_tables()
    return _DEFAULT_GRAMMAR_CACHE


def sample_constrained_json(
    seed: int = 0,
    *,
    min_fields: int = 1,
    adversarial_bias: float = 12.0,
) -> dict[str, object]:
    """Sample a full JSON object under xgrammar CI+CD masking with adversarial illegal logits."""
    rng = np.random.default_rng(seed)
    ci_tables, cd_tables = _get_default_grammar_tables()
    vocab_size = len(AGENT_JSON_VOCAB)

    state = "START"
    ctx: dict[str, object] = {"used_keys": set(), "min_fields": int(min_fields)}
    emitted_ids: list[int] = []
    total_cd_checks = 0
    total_steps = 0

    while state != "END":
        # Deliberately inflate logits of malformed distractor tokens (ids 17..23).
        logits = rng.normal(0.0, 2.0, size=vocab_size)
        logits[17:] += adversarial_bias

        step_res = xgrammar_bitmask_step(
            logits,
            state,
            ci_tables[state],
            cd_tables[state],
            default_cd_checker,
            ctx,
        )
        probs = step_res["probs"]
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        tok_id = int(np.searchsorted(cdf, float(rng.random()), side="right"))
        if tok_id >= vocab_size:
            tok_id = vocab_size - 1
        total_cd_checks += int(step_res["cd_checked_count"])
        total_steps += 1
        if tok_id != 16:
            emitted_ids.append(tok_id)
        state, ctx = advance_json_fsm(state, tok_id, ctx)

    text = "".join(AGENT_JSON_VOCAB[i] for i in emitted_ids)
    parsed = json.loads(text)
    return {
        "json_text": text,
        "parsed": parsed,
        "steps": total_steps,
        "total_cd_checks": total_cd_checks,
        "online_check_fraction": float(total_cd_checks) / float(total_steps * vocab_size),
    }


def truncate_by_played_ms(
    words: Sequence[tuple[str, float, float]],
    played_ms: float,
    *,
    theta_cov: float = 0.5,
) -> dict[str, object]:
    """Truncate assistant transcript by acoustic word coverage at barge-in ``played_ms``.

    For each word ``(token, start_ms, end_ms)`` with duration ``d = end_ms - start_ms``:
    - Played overlap: ``overlap = max(0, min(played_ms, end_ms) - start_ms)``.
    - Coverage: ``cov = overlap / d`` (or ``1.0`` if ``d == 0`` and ``start_ms <= played_ms``).
    - Keep word iff ``cov >= theta_cov`` (default ``0.5``).
    """
    if not (0.0 <= theta_cov <= 1.0):
        raise ValueError("theta_cov must lie in [0.0, 1.0]")
    if played_ms < 0.0:
        raise ValueError("played_ms must be >= 0.0")

    kept_words: list[str] = []
    dropped_words: list[str] = []
    coverages: list[dict[str, object]] = []

    for word, start_ms, end_ms in words:
        s = float(start_ms)
        e = float(end_ms)
        if e < s:
            raise ValueError(f"word {word!r} has end_ms < start_ms ({e} < {s})")
        dur = e - s
        if dur > 0.0:
            overlap = max(0.0, min(float(played_ms), e) - s)
            cov = overlap / dur
        else:
            cov = 1.0 if s <= float(played_ms) else 0.0

        kept = bool(cov >= theta_cov - 1e-12)
        if kept:
            kept_words.append(str(word))
        else:
            dropped_words.append(str(word))
        coverages.append(
            {
                "word": str(word),
                "start_ms": s,
                "end_ms": e,
                "coverage": float(cov),
                "kept": kept,
            }
        )

    return {
        "played_ms": float(played_ms),
        "theta_cov": float(theta_cov),
        "kept_words": kept_words,
        "dropped_words": dropped_words,
        "kept_text": " ".join(kept_words),
        "word_coverages": coverages,
    }


def run_demo() -> dict[str, object]:
    """Run G29 constrained JSON rollouts and barge-in played_ms truncation demo."""
    n_rollouts = 8
    valid_count = 0
    cd_fractions: list[float] = []
    sample_json = ""
    for seed in range(n_rollouts):
        out = sample_constrained_json(seed=seed, min_fields=2, adversarial_bias=15.0)
        if isinstance(out["parsed"], dict) and len(out["parsed"]) >= 2:
            valid_count += 1
        cd_fractions.append(float(out["online_check_fraction"]))
        if seed == 0:
            sample_json = str(out["json_text"])

    timeline = [
        ("Sure", 0.0, 180.0),
        ("turning", 180.0, 420.0),
        ("down", 420.0, 620.0),       # at 520 ms: (520-420)/200 = 0.50 -> kept
        ("bedroom", 620.0, 920.0),    # at 520 ms: 0.00 -> dropped
        ("lights", 920.0, 1180.0),    # at 520 ms: 0.00 -> dropped
    ]
    trunc_520 = truncate_by_played_ms(timeline, played_ms=520.0, theta_cov=0.5)
    trunc_519 = truncate_by_played_ms(timeline, played_ms=519.0, theta_cov=0.5)

    return {
        "kernel_id": "G29",
        "constrained_json": {
            "n_rollouts": n_rollouts,
            "valid_json_count": valid_count,
            "valid_rate": float(valid_count) / float(n_rollouts),
            "mean_online_cd_fraction": float(np.mean(cd_fractions)),
            "sample_json": sample_json,
        },
        "played_ms_truncation": {
            "at_520ms_kept": trunc_520["kept_words"],
            "at_520ms_dropped": trunc_520["dropped_words"],
            "at_519ms_kept": trunc_519["kept_words"],
            "at_519ms_dropped": trunc_519["dropped_words"],
        },
    }


__all__ = [
    "AGENT_JSON_VOCAB",
    "advance_json_fsm",
    "build_agent_json_grammar_tables",
    "default_cd_checker",
    "pack_bitmask",
    "run_demo",
    "sample_constrained_json",
    "truncate_by_played_ms",
    "unpack_bitmask",
    "xgrammar_bitmask_step",
]
