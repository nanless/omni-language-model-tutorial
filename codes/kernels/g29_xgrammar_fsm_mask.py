"""G29 (Ch21): xgrammar Offline-CI / Online-CD Dual-Set FSM & Byte-PDA Constrained Decoding
& Barge-In ``played_ms`` Word Coverage Truncation.

Demonstrates Voice Agent structured-control mechanisms:
1. ``xgrammar`` adaptive token mask cache (both flat FSM and full recursive Byte-PDA):
   - Offline Context-Independent (CI) ``uint32`` bitmask precomputed once per state.
   - Online Context-Dependent (CD) narrow token check evaluated at decode time only
     for stack/context-sensitive tokens.
   - Full arbitrary-depth recursive JSON Pushdown Automaton (``BytePDAGrammar``) with
     ``PersistentTreeStack`` (O(1) branch/push/pop/rollback), ``BPEPrefixTrie``
     shared-prefix pruning, and ``xgrammar_pda_compile_ci_cd`` CI/CD vocabulary split.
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


# ---------------------------------------------------------------------------
# Recursive Arbitrary-Depth JSON Byte-PDA + PersistentTreeStack + BPEPrefixTrie
# ---------------------------------------------------------------------------

_WHITESPACE_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D))
_DIGIT_BYTES = frozenset(range(0x30, 0x3A))
_NONZERO_DIGIT_BYTES = frozenset(range(0x31, 0x3A))
_HEX_BYTES = frozenset(
    list(range(0x30, 0x3A)) + list(range(0x41, 0x47)) + list(range(0x61, 0x67))
)
_SIMPLE_ESC_BYTES = frozenset(ord(c) for c in ('"', "\\", "/", "b", "f", "n", "r", "t"))

_PDA_NUMBER_END_STATES = frozenset(("NUM_ZERO", "NUM_INT", "NUM_FRAC", "NUM_EXP_DIG"))
_PDA_ACCEPT_CONTROL_STATES = frozenset(("AFTER_VALUE", "NUM_ZERO", "NUM_INT", "NUM_FRAC", "NUM_EXP_DIG"))

# Exact RFC 3629 UTF-8 continuation states: suffix -> (min_byte, max_byte, next_suffix, utf8_remaining)
_UTF8_CONT_RULES: dict[str, tuple[int, int, str, int]] = {
    "UTF8_C1": (0x80, 0xBF, "BODY", 1),
    "UTF8_C2": (0x80, 0xBF, "UTF8_C1", 2),
    "UTF8_C3": (0x80, 0xBF, "UTF8_C2", 3),
    "UTF8_E0": (0xA0, 0xBF, "UTF8_C1", 2),  # disallow overlong 3-byte (< U+0800)
    "UTF8_ED": (0x80, 0x9F, "UTF8_C1", 2),  # disallow UTF-16 surrogates (U+D800..U+DFFF)
    "UTF8_F0": (0x90, 0xBF, "UTF8_C2", 3),  # disallow overlong 4-byte (< U+10000)
    "UTF8_F4": (0x80, 0x8F, "UTF8_C2", 3),  # disallow > U+10FFFF
}

PDA_CONTROL_STATES: tuple[str, ...] = (
    "VALUE",
    "OBJ_START",
    "OBJ_KEY",
    "OBJ_COLON",
    "ARR_START",
    "KEY_STR_BODY",
    "KEY_STR_ESC",
    "KEY_STR_U1",
    "KEY_STR_U2",
    "KEY_STR_U3",
    "KEY_STR_U4",
    "KEY_STR_UTF8_C1",
    "KEY_STR_UTF8_C2",
    "KEY_STR_UTF8_C3",
    "KEY_STR_UTF8_E0",
    "KEY_STR_UTF8_ED",
    "KEY_STR_UTF8_F0",
    "KEY_STR_UTF8_F4",
    "VAL_STR_BODY",
    "VAL_STR_ESC",
    "VAL_STR_U1",
    "VAL_STR_U2",
    "VAL_STR_U3",
    "VAL_STR_U4",
    "VAL_STR_UTF8_C1",
    "VAL_STR_UTF8_C2",
    "VAL_STR_UTF8_C3",
    "VAL_STR_UTF8_E0",
    "VAL_STR_UTF8_ED",
    "VAL_STR_UTF8_F0",
    "VAL_STR_UTF8_F4",
    "NUM_NEG",
    "NUM_ZERO",
    "NUM_INT",
    "NUM_DOT",
    "NUM_FRAC",
    "NUM_EXP",
    "NUM_EXP_SIGN",
    "NUM_EXP_DIG",
    "TRUE_1",
    "TRUE_2",
    "TRUE_3",
    "FALSE_1",
    "FALSE_2",
    "FALSE_3",
    "FALSE_4",
    "NULL_1",
    "NULL_2",
    "NULL_3",
    "AFTER_VALUE",
)


class PersistentTreeStack:
    """Immutable tree-structured stack supporting O(1) push, pop, fork, and rollback.

    Each stack state is identified by an integer node ID (``-1`` denotes the empty
    stack). Pushing creates a new child node pointing to the parent ID without
    copying prior stack frames, enabling zero-copy branching during trie DFS and
    speculative decoding.
    """

    EMPTY_ID: int = -1

    def __init__(self) -> None:
        # Each entry is (symbol, parent_id, depth)
        self._nodes: list[tuple[str, int, int]] = []

    @property
    def root_id(self) -> int:
        return self.EMPTY_ID

    def push(self, stack_id: int, symbol: str) -> int:
        """Push ``symbol`` onto ``stack_id`` in O(1) and return the new stack node ID."""
        if stack_id == self.EMPTY_ID:
            depth = 1
        else:
            depth = self._nodes[stack_id][2] + 1
        node_id = len(self._nodes)
        self._nodes.append((symbol, stack_id, depth))
        return node_id

    def pop(self, stack_id: int) -> tuple[str, int]:
        """Pop the top symbol in O(1), returning ``(symbol, parent_stack_id)``."""
        if stack_id == self.EMPTY_ID:
            raise IndexError("Cannot pop from empty PersistentTreeStack")
        sym, parent_id, _ = self._nodes[stack_id]
        return sym, parent_id

    def top(self, stack_id: int) -> str | None:
        """Peek at the top symbol of ``stack_id`` (``None`` if empty)."""
        if stack_id == self.EMPTY_ID:
            return None
        return self._nodes[stack_id][0]

    def depth(self, stack_id: int) -> int:
        """Return stack depth in O(1)."""
        if stack_id == self.EMPTY_ID:
            return 0
        return self._nodes[stack_id][2]

    def to_tuple(self, stack_id: int) -> tuple[str, ...]:
        """Materialize stack contents from bottom to top."""
        out: list[str] = []
        cur = stack_id
        while cur != self.EMPTY_ID:
            sym, cur, _ = self._nodes[cur]
            out.append(sym)
        out.reverse()
        return tuple(out)


class BytePDAGrammar:
    """Byte-level Pushdown Automaton (PDA) for arbitrary-depth recursive RFC 8259 JSON.

    Supports arbitrarily nested JSON objects ``{...}`` and arrays ``[...]``, strings
    (with escape sequences including ``\\uXXXX``), numbers, ``true``, ``false``, ``null``,
    and ASCII whitespace, backed by ``PersistentTreeStack``.
    """

    def __init__(self, stack: PersistentTreeStack | None = None) -> None:
        self.stack = PersistentTreeStack() if stack is None else stack

    def initial_state(self) -> tuple[str, int]:
        """Return initial ``(control_state, stack_id)`` expecting a root JSON value."""
        return ("VALUE", self.stack.root_id)

    def stack_depth(self, stack_id: int) -> int:
        return self.stack.depth(stack_id)

    @staticmethod
    def utf8_remaining(state: str) -> int:
        """Return number of pending UTF-8 continuation bytes expected in ``state`` (0..3)."""
        if "_STR_" in state:
            suffix = state.split("_STR_", 1)[1]
            rule = _UTF8_CONT_RULES.get(suffix)
            if rule is not None:
                return rule[3]
        return 0

    def is_accepting(self, state: str, stack_id: int) -> bool:
        """True iff a complete valid JSON document has been parsed with empty stack."""
        return state in _PDA_ACCEPT_CONTROL_STATES and self.stack.depth(stack_id) == 0

    def _step_value_start(self, b: int, stack_id: int) -> tuple[str, int] | None:
        if b == 0x7B:  # '{'
            return ("OBJ_START", self.stack.push(stack_id, "OBJ"))
        if b == 0x5B:  # '['
            return ("ARR_START", self.stack.push(stack_id, "ARR"))
        if b == 0x22:  # '"'
            return ("VAL_STR_BODY", stack_id)
        if b == 0x2D:  # '-'
            return ("NUM_NEG", stack_id)
        if b == 0x30:  # '0'
            return ("NUM_ZERO", stack_id)
        if b in _NONZERO_DIGIT_BYTES:
            return ("NUM_INT", stack_id)
        if b == 0x74:  # 't'
            return ("TRUE_1", stack_id)
        if b == 0x66:  # 'f'
            return ("FALSE_1", stack_id)
        if b == 0x6E:  # 'n'
            return ("NULL_1", stack_id)
        return None

    def _step_delimiter(self, b: int, stack_id: int) -> tuple[str, int] | None:
        if b in _WHITESPACE_BYTES:
            return ("AFTER_VALUE", stack_id)
        top = self.stack.top(stack_id)
        if b == 0x2C:  # ','
            if top == "OBJ":
                return ("OBJ_KEY", stack_id)
            if top == "ARR":
                return ("VALUE", stack_id)
            return None
        if b == 0x7D:  # '}'
            if top == "OBJ":
                _, parent = self.stack.pop(stack_id)
                return ("AFTER_VALUE", parent)
            return None
        if b == 0x5D:  # ']'
            if top == "ARR":
                _, parent = self.stack.pop(stack_id)
                return ("AFTER_VALUE", parent)
            return None
        return None

    def step_byte(self, state: str, stack_id: int, byte_val: int) -> tuple[str, int] | None:
        """Advance PDA by one byte ``0..255``; return ``None`` if illegal."""
        b = int(byte_val)
        if b < 0 or b > 255:
            return None

        if state == "VALUE":
            if b in _WHITESPACE_BYTES:
                return ("VALUE", stack_id)
            return self._step_value_start(b, stack_id)

        if state == "ARR_START":
            if b in _WHITESPACE_BYTES:
                return ("ARR_START", stack_id)
            if b == 0x5D:  # ']'
                if self.stack.top(stack_id) == "ARR":
                    _, parent = self.stack.pop(stack_id)
                    return ("AFTER_VALUE", parent)
                return None
            return self._step_value_start(b, stack_id)

        if state == "OBJ_START":
            if b in _WHITESPACE_BYTES:
                return ("OBJ_START", stack_id)
            if b == 0x7D:  # '}'
                if self.stack.top(stack_id) == "OBJ":
                    _, parent = self.stack.pop(stack_id)
                    return ("AFTER_VALUE", parent)
                return None
            if b == 0x22:  # '"'
                return ("KEY_STR_BODY", stack_id)
            return None

        if state == "OBJ_KEY":
            if b in _WHITESPACE_BYTES:
                return ("OBJ_KEY", stack_id)
            if b == 0x22:  # '"'
                return ("KEY_STR_BODY", stack_id)
            return None

        if state == "OBJ_COLON":
            if b in _WHITESPACE_BYTES:
                return ("OBJ_COLON", stack_id)
            if b == 0x3A:  # ':'
                return ("VALUE", stack_id)
            return None

        if state == "KEY_STR_BODY" or state == "VAL_STR_BODY":
            is_key = state == "KEY_STR_BODY"
            prefix = "KEY" if is_key else "VAL"
            if b == 0x22:  # '"'
                return ("OBJ_COLON" if is_key else "AFTER_VALUE", stack_id)
            if b == 0x5C:  # '\\'
                return (f"{prefix}_STR_ESC", stack_id)
            if 0x20 <= b <= 0x7F:
                return (state, stack_id)
            if 0xC2 <= b <= 0xDF:
                return (f"{prefix}_STR_UTF8_C1", stack_id)
            if b == 0xE0:
                return (f"{prefix}_STR_UTF8_E0", stack_id)
            if (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
                return (f"{prefix}_STR_UTF8_C2", stack_id)
            if b == 0xED:
                return (f"{prefix}_STR_UTF8_ED", stack_id)
            if b == 0xF0:
                return (f"{prefix}_STR_UTF8_F0", stack_id)
            if 0xF1 <= b <= 0xF3:
                return (f"{prefix}_STR_UTF8_C3", stack_id)
            if b == 0xF4:
                return (f"{prefix}_STR_UTF8_F4", stack_id)
            return None

        if "_STR_UTF8_" in state:
            prefix, suffix = state.split("_STR_", 1)
            rule = _UTF8_CONT_RULES.get(suffix)
            if rule is not None:
                lo, hi, nxt_suffix, _ = rule
                if lo <= b <= hi:
                    return (f"{prefix}_STR_{nxt_suffix}", stack_id)
                return None

        if state == "KEY_STR_ESC" or state == "VAL_STR_ESC":
            prefix = "KEY" if state.startswith("KEY") else "VAL"
            if b in _SIMPLE_ESC_BYTES:
                return (f"{prefix}_STR_BODY", stack_id)
            if b == 0x75:  # 'u'
                return (f"{prefix}_STR_U1", stack_id)
            return None

        if state.endswith(("_U1", "_U2", "_U3", "_U4")):
            if b not in _HEX_BYTES:
                return None
            prefix = "KEY" if state.startswith("KEY") else "VAL"
            step_idx = int(state[-1])
            nxt = f"{prefix}_STR_BODY" if step_idx == 4 else f"{prefix}_STR_U{step_idx + 1}"
            return (nxt, stack_id)

        if state == "NUM_NEG":
            if b == 0x30:
                return ("NUM_ZERO", stack_id)
            if b in _NONZERO_DIGIT_BYTES:
                return ("NUM_INT", stack_id)
            return None

        if state == "NUM_ZERO":
            if b == 0x2E:  # '.'
                return ("NUM_DOT", stack_id)
            if b in (0x65, 0x45):  # 'e', 'E'
                return ("NUM_EXP", stack_id)
            return self._step_delimiter(b, stack_id)

        if state == "NUM_INT":
            if b in _DIGIT_BYTES:
                return ("NUM_INT", stack_id)
            if b == 0x2E:
                return ("NUM_DOT", stack_id)
            if b in (0x65, 0x45):
                return ("NUM_EXP", stack_id)
            return self._step_delimiter(b, stack_id)

        if state == "NUM_DOT":
            if b in _DIGIT_BYTES:
                return ("NUM_FRAC", stack_id)
            return None

        if state == "NUM_FRAC":
            if b in _DIGIT_BYTES:
                return ("NUM_FRAC", stack_id)
            if b in (0x65, 0x45):
                return ("NUM_EXP", stack_id)
            return self._step_delimiter(b, stack_id)

        if state == "NUM_EXP":
            if b in (0x2B, 0x2D):  # '+', '-'
                return ("NUM_EXP_SIGN", stack_id)
            if b in _DIGIT_BYTES:
                return ("NUM_EXP_DIG", stack_id)
            return None

        if state == "NUM_EXP_SIGN":
            if b in _DIGIT_BYTES:
                return ("NUM_EXP_DIG", stack_id)
            return None

        if state == "NUM_EXP_DIG":
            if b in _DIGIT_BYTES:
                return ("NUM_EXP_DIG", stack_id)
            return self._step_delimiter(b, stack_id)

        if state == "TRUE_1":
            return ("TRUE_2", stack_id) if b == 0x72 else None
        if state == "TRUE_2":
            return ("TRUE_3", stack_id) if b == 0x75 else None
        if state == "TRUE_3":
            return ("AFTER_VALUE", stack_id) if b == 0x65 else None

        if state == "FALSE_1":
            return ("FALSE_2", stack_id) if b == 0x61 else None
        if state == "FALSE_2":
            return ("FALSE_3", stack_id) if b == 0x6C else None
        if state == "FALSE_3":
            return ("FALSE_4", stack_id) if b == 0x73 else None
        if state == "FALSE_4":
            return ("AFTER_VALUE", stack_id) if b == 0x65 else None

        if state == "NULL_1":
            return ("NULL_2", stack_id) if b == 0x75 else None
        if state == "NULL_2":
            return ("NULL_3", stack_id) if b == 0x6C else None
        if state == "NULL_3":
            return ("AFTER_VALUE", stack_id) if b == 0x6C else None

        if state == "AFTER_VALUE":
            return self._step_delimiter(b, stack_id)

        raise ValueError(f"Unknown BytePDAGrammar control state: {state!r}")

    def step_bytes(self, state: str, stack_id: int, data: bytes | str) -> tuple[str, int] | None:
        """Advance PDA across a sequence of bytes (or UTF-8 str); return ``None`` if illegal."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        cur_state, cur_stack = state, stack_id
        for b in raw:
            nxt = self.step_byte(cur_state, cur_stack, b)
            if nxt is None:
                return None
            cur_state, cur_stack = nxt
        return (cur_state, cur_stack)

    def allowed_bytes(self, state: str, stack_id: int) -> np.ndarray:
        """Return a 256-element boolean mask of legal next bytes from ``(state, stack_id)``."""
        mask = np.zeros(256, dtype=bool)
        for b in range(256):
            if self.step_byte(state, stack_id, b) is not None:
                mask[b] = True
        return mask

    def validate_bytes(self, data: bytes | str) -> bool:
        """Return True iff ``data`` is a complete, syntactically valid JSON payload."""
        state, stack_id = self.initial_state()
        res = self.step_bytes(state, stack_id, data)
        if res is None:
            return False
        return self.is_accepting(res[0], res[1])


class BPEPrefixTrie:
    """Byte-level prefix trie over a BPE vocabulary for shared-prefix PDA mask pruning."""

    def __init__(
        self,
        vocab: Sequence[bytes | str],
        *,
        eos_token_id: int | None = None,
    ) -> None:
        self.vocab_size = len(vocab)
        self.eos_token_id = eos_token_id
        self.token_bytes: list[bytes] = []
        self.children: list[dict[int, int]] = [{}]
        self.terminal_tokens: list[list[int]] = [[]]

        for tid, tok in enumerate(vocab):
            if eos_token_id is not None and tid == eos_token_id:
                self.token_bytes.append(b"")
                continue
            b_seq = tok.encode("utf-8") if isinstance(tok, str) else bytes(tok)
            self.token_bytes.append(b_seq)
            if len(b_seq) == 0:
                continue
            node = 0
            for b in b_seq:
                nxt = self.children[node].get(b)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][b] = nxt
                    self.children.append({})
                    self.terminal_tokens.append([])
                node = nxt
            self.terminal_tokens[node].append(tid)

    @property
    def num_nodes(self) -> int:
        return len(self.children)

    def collect_subtree_tokens(self, node_id: int) -> list[int]:
        """Collect all token IDs terminating inside the subtree rooted at ``node_id``."""
        out: list[int] = []
        stack = [node_id]
        while stack:
            cur = stack.pop()
            if self.terminal_tokens[cur]:
                out.extend(self.terminal_tokens[cur])
            stack.extend(self.children[cur].values())
        return out

    def match_allowed_tokens(
        self,
        pda: BytePDAGrammar,
        state: str,
        stack_id: int,
    ) -> np.ndarray:
        """Compute exact legal token mask via prefix-pruned DFS on ``BytePDAGrammar``."""
        allowed = np.zeros(self.vocab_size, dtype=bool)
        if self.eos_token_id is not None and pda.is_accepting(state, stack_id):
            allowed[self.eos_token_id] = True

        # DFS stack: (trie_node, pda_state, persistent_stack_id)
        dfs: list[tuple[int, str, int]] = [(0, state, stack_id)]
        while dfs:
            node, cur_s, cur_stk = dfs.pop()
            for b, child in self.children[node].items():
                nxt = pda.step_byte(cur_s, cur_stk, b)
                if nxt is None:
                    continue
                nxt_s, nxt_stk = nxt
                for tid in self.terminal_tokens[child]:
                    allowed[tid] = True
                if self.children[child]:
                    dfs.append((child, nxt_s, nxt_stk))
        return allowed


def _is_external_stack_dependent(state: str, byte_val: int, local_depth: int) -> bool:
    """Return True if transition ``(state, byte_val)`` inspects the unknown external stack."""
    if local_depth > 0:
        return False
    if state == "OBJ_START" and byte_val == 0x7D:  # '}' pops external OBJ frame
        return True
    if state == "ARR_START" and byte_val == 0x5D:  # ']' pops external ARR frame
        return True
    if state in _PDA_ACCEPT_CONTROL_STATES and byte_val in (0x2C, 0x7D, 0x5D):  # ',', '}', ']'
        return True
    return False


def xgrammar_pda_compile_ci_cd(
    vocab: Sequence[bytes | str],
    pda: BytePDAGrammar | None = None,
    *,
    eos_token_id: int | None = None,
) -> dict[str, object]:
    """Compile offline Context-Independent (CI) ``uint32`` bitmasks and Context-Dependent (CD)
    token lists for every control state of ``BytePDAGrammar`` using ``BPEPrefixTrie``.

    For each PDA control state ``s``, partitions the full vocabulary ``V`` into:
    - **CI-Accepted**: tokens valid from ``s`` without inspecting the caller's stack
      (stored directly in the precomputed ``uint32`` bitmask ``ci_bitmasks[s]``);
    - **CI-Rejected**: tokens syntactically illegal from ``s`` regardless of caller stack;
    - **CD (Context-Dependent)**: tokens whose transition reads/pops the caller's external
      stack (or ``eos_token_id`` in accepting control states) and must be checked online.

    Guarantees ``ci_fraction + cd_fraction == 1.0`` per state and globally.
    """
    grammar = BytePDAGrammar() if pda is None else pda
    trie = BPEPrefixTrie(vocab, eos_token_id=eos_token_id)
    vocab_size = trie.vocab_size

    ci_bitmasks: dict[str, np.ndarray] = {}
    cd_token_ids: dict[str, tuple[int, ...]] = {}
    state_stats: dict[str, dict[str, float | int]] = {}

    total_ci_accepted = 0
    total_ci_rejected = 0
    total_cd = 0

    for ctrl_state in PDA_CONTROL_STATES:
        ci_accept_mask = np.zeros(vocab_size, dtype=bool)
        cd_set: set[int] = set()

        if eos_token_id is not None and ctrl_state in _PDA_ACCEPT_CONTROL_STATES:
            cd_set.add(int(eos_token_id))

        # Local-only PersistentTreeStack starting from depth 0 (external stack unknown).
        local_pda = BytePDAGrammar()
        dfs: list[tuple[int, str, int]] = [(0, ctrl_state, local_pda.stack.root_id)]
        while dfs:
            node, cur_s, cur_local_stk = dfs.pop()
            local_depth = local_pda.stack.depth(cur_local_stk)
            for b, child in trie.children[node].items():
                if _is_external_stack_dependent(cur_s, b, local_depth):
                    # Entire subtree depends on the caller's stack -> classify as CD.
                    cd_set.update(trie.collect_subtree_tokens(child))
                    continue
                nxt = local_pda.step_byte(cur_s, cur_local_stk, b)
                if nxt is None:
                    # Pruned subtree is CI-Rejected regardless of caller stack.
                    continue
                nxt_s, nxt_local_stk = nxt
                for tid in trie.terminal_tokens[child]:
                    ci_accept_mask[tid] = True
                if trie.children[child]:
                    dfs.append((child, nxt_s, nxt_local_stk))

        ci_bitmasks[ctrl_state] = pack_bitmask(ci_accept_mask)
        cd_sorted = tuple(sorted(cd_set))
        cd_token_ids[ctrl_state] = cd_sorted

        n_ci_acc = int(np.count_nonzero(ci_accept_mask))
        n_cd = len(cd_sorted)
        n_ci_rej = vocab_size - n_ci_acc - n_cd
        total_ci_accepted += n_ci_acc
        total_ci_rejected += n_ci_rej
        total_cd += n_cd

        state_stats[ctrl_state] = {
            "ci_accepted": n_ci_acc,
            "ci_rejected": n_ci_rej,
            "ci_total": n_ci_acc + n_ci_rej,
            "cd_total": n_cd,
            "ci_fraction": float(n_ci_acc + n_ci_rej) / float(vocab_size) if vocab_size else 1.0,
            "cd_fraction": float(n_cd) / float(vocab_size) if vocab_size else 0.0,
        }

    denom = float(len(PDA_CONTROL_STATES) * max(vocab_size, 1))
    ci_fraction = float(total_ci_accepted + total_ci_rejected) / denom
    cd_fraction = float(total_cd) / denom

    return {
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "trie": trie,
        "ci_bitmasks": ci_bitmasks,
        "cd_token_ids": cd_token_ids,
        "state_stats": state_stats,
        "ci_fraction": ci_fraction,
        "cd_fraction": cd_fraction,
        "mean_ci_accepted_per_state": float(total_ci_accepted) / float(len(PDA_CONTROL_STATES)),
        "mean_cd_per_state": float(total_cd) / float(len(PDA_CONTROL_STATES)),
        "pda_states": PDA_CONTROL_STATES,
    }


def xgrammar_pda_mask_step(
    logits: np.ndarray,
    state: str,
    stack_id: int,
    compiled: dict[str, object],
    pda: BytePDAGrammar,
) -> dict[str, object]:
    """Apply compiled Byte-PDA offline-CI bitmask + online-CD stack evaluation to logits."""
    raw = np.asarray(logits, dtype=np.float64)
    vocab_size = int(compiled["vocab_size"])
    if raw.ndim != 1 or raw.size != vocab_size:
        raise ValueError(f"logits must be 1D of length {vocab_size}")

    ci_bitmask = compiled["ci_bitmasks"][state]
    cd_ids = compiled["cd_token_ids"][state]
    trie: BPEPrefixTrie = compiled["trie"]
    eos_id = compiled["eos_token_id"]

    allowed_mask = unpack_bitmask(ci_bitmask, vocab_size)
    cd_allowed = 0
    for tid in cd_ids:
        if eos_id is not None and tid == eos_id:
            if pda.is_accepting(state, stack_id):
                allowed_mask[tid] = True
                cd_allowed += 1
        else:
            if pda.step_bytes(state, stack_id, trie.token_bytes[tid]) is not None:
                allowed_mask[tid] = True
                cd_allowed += 1

    allowed_idx = np.flatnonzero(allowed_mask)
    if allowed_idx.size == 0:
        raise ValueError(f"Byte-PDA grammar deadlock at state={state}, depth={pda.stack_depth(stack_id)}")

    masked_logits = np.full(vocab_size, -np.inf, dtype=np.float64)
    allowed_raw = raw[allowed_idx]
    masked_logits[allowed_idx] = allowed_raw
    exp_allowed = np.exp(allowed_raw - float(np.max(allowed_raw)))
    probs = np.zeros(vocab_size, dtype=np.float64)
    probs[allowed_idx] = exp_allowed / float(np.sum(exp_allowed))

    return {
        "masked_logits": masked_logits,
        "probs": probs,
        "allowed_mask": allowed_mask,
        "combined_bitmask": pack_bitmask(allowed_mask),
        "cd_checked_count": len(cd_ids),
        "cd_allowed_count": cd_allowed,
        "ci_fraction_state": float(compiled["state_stats"][state]["ci_fraction"]),
        "cd_fraction_state": float(compiled["state_stats"][state]["cd_fraction"]),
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
    "BPEPrefixTrie",
    "BytePDAGrammar",
    "PDA_CONTROL_STATES",
    "PersistentTreeStack",
    "advance_json_fsm",
    "build_agent_json_grammar_tables",
    "default_cd_checker",
    "pack_bitmask",
    "run_demo",
    "sample_constrained_json",
    "truncate_by_played_ms",
    "unpack_bitmask",
    "xgrammar_bitmask_step",
    "xgrammar_pda_compile_ci_cd",
    "xgrammar_pda_mask_step",
]
