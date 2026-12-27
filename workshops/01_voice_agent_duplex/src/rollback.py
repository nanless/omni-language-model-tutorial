"""Workshop 1: Word-timestamped Phantom Context Rollback with event-ID deduplication.

Replaces naive character-proportional slicing with TTS word-level timestamps
(with explicit proportional fallback only when timestamps are absent) and
enforces idempotent event-ID deduplication so retried barge-in signals never
double-bump the generation fence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Sequence

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\s]")


@dataclass(frozen=True)
class WordTiming:
    """Single spoken token aligned to client playback clock in milliseconds."""

    word: str
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise ValueError(f"Invalid timing span: [{self.start_ms}, {self.end_ms}]")


def synthesize_word_timings(
    text: str,
    *,
    start_offset_ms: int = 0,
    zh_char_ms: int = 190,
    latin_word_ms: int = 240,
    punct_pause_ms: int = 120,
) -> list[WordTiming]:
    """Generate deterministic bilingual word-level timestamps for offline/TTS-stub runs."""
    tokens = _TOKEN_RE.findall(text)
    cursor = max(0, int(start_offset_ms))
    timings: list[WordTiming] = []
    for tok in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]", tok):
            dur = zh_char_ms
        elif re.fullmatch(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", tok):
            dur = max(140, min(480, int(latin_word_ms * (0.65 + 0.08 * len(tok)))))
        else:
            dur = punct_pause_ms
        timings.append(WordTiming(word=tok, start_ms=cursor, end_ms=cursor + dur))
        cursor += dur
    return timings


def _join_tokens(tokens: Sequence[str]) -> str:
    """Reconstruct natural spacing for bilingual Mandarin + English token sequences."""
    parts: list[str] = []
    for tok in tokens:
        if not parts:
            parts.append(tok)
            continue
        prev = parts[-1]
        is_prev_ascii = bool(re.search(r"[A-Za-z0-9]$", prev))
        is_cur_ascii = bool(re.match(r"^[A-Za-z0-9]", tok))
        is_punct = bool(re.fullmatch(r"[,.;:!?，。；：！？、]", tok))
        if is_punct:
            parts.append(tok)
        elif is_prev_ascii and is_cur_ascii:
            parts.append(" " + tok)
        elif is_prev_ascii != is_cur_ascii and not re.fullmatch(r"[,.;:!?，。；：！？、]", prev[-1:]):
            parts.append(" " + tok)
        else:
            parts.append(tok)
    return "".join(parts).strip()


@dataclass
class GenerationFence:
    """Monotonic epoch guard inspired by Gander (arXiv:2609.08977)."""

    gen: int = 0

    def bump(self) -> int:
        self.gen += 1
        return self.gen


@dataclass
class PhantomRollbackController:
    """Client-playback-synced context rollback with word timestamps and event deduplication."""

    history: list[dict[str, Any]] = field(default_factory=list)
    active: dict[str, Any] | None = None
    generation_id: int = 0
    turns: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_truncations: list[dict[str, Any]] = field(default_factory=list)
    seen_event_ids: set[str] = field(default_factory=set)
    event_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def start_turn(
        self,
        item_id: str,
        text: str,
        total_ms: int,
        *,
        word_timings: Sequence[WordTiming] | None = None,
        started_at_s: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Playback item_id must be a non-empty string")
        if item_id in self.turns:
            raise ValueError(f"Duplicate playback item_id: {item_id!r}")
        timings = list(word_timings) if word_timings is not None else []
        resolved_total = max(1, int(total_ms))
        if timings:
            resolved_total = max(resolved_total, timings[-1].end_ms)
        turn = {
            "id": item_id,
            "text": text,
            "ms": resolved_total,
            "word_timings": timings,
            "started_at_s": time.monotonic() if started_at_s is None else float(started_at_s),
            "cut": False,
        }
        self.active = turn
        self.turns[item_id] = turn
        self.history.append({"role": "assistant", "item_id": item_id, "content": text})
        return turn

    def elapsed_played_ms(self, now_s: float | None = None) -> int:
        if not self.active:
            return 0
        current_s = time.monotonic() if now_s is None else float(now_s)
        elapsed = int(round(max(0.0, current_s - self.active["started_at_s"]) * 1000.0))
        return min(elapsed, self.active["ms"])

    def on_barge_in(
        self,
        played_ms: int | None = None,
        now_s: float | None = None,
        *,
        item_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Truncate unspoken phantom text at ``played_ms`` with event-ID deduplication.

        Returns a ``conversation.item.truncate`` payload (annotated with rollback
        diagnostics) or ``None`` if no valid target turn can be truncated. If the
        same ``event_id`` is re-delivered, returns the cached payload with
        ``deduplicated=True`` without bumping ``generation_id`` again.
        """
        if event_id is not None:
            if not isinstance(event_id, str) or not event_id.strip():
                raise ValueError("event_id must be a non-empty string when provided")
            if event_id in self.seen_event_ids:
                cached = self.event_results.get(event_id)
                if cached is None:
                    return None
                return dict(cached, deduplicated=True)

        turn = (
            self.active
            if item_id is None and len(self.turns) == 1
            else self.turns.get(item_id or "")
        )
        if not turn or turn["cut"]:
            if event_id is not None:
                self.seen_event_ids.add(event_id)
            return None

        if played_ms is None:
            if turn is not self.active:
                return None
            resolved_ms = self.elapsed_played_ms(now_s)
        else:
            if type(played_ms) is not int or played_ms < 0:
                raise ValueError("played_ms must be a non-negative int")
            resolved_ms = played_ms

        self.generation_id += 1
        clamped_ms = max(0, min(resolved_ms, turn["ms"]))
        turn["cut"] = True

        timings: list[WordTiming] = turn["word_timings"]
        if timings:
            spoken_tokens = [wt.word for wt in timings if wt.start_ms < clamped_ms]
            total_units = len(timings)
            kept_units = len(spoken_tokens)
            spoken_prefix = _join_tokens(spoken_tokens)
            mode = "word_timestamps"
        else:
            total_units = max(1, len(turn["text"]))
            kept_units = int(round(len(turn["text"]) * (clamped_ms / float(turn["ms"]))))
            spoken_prefix = turn["text"][:kept_units].rstrip()
            mode = "proportional_fallback"

        if kept_units < total_units:
            spoken_prefix = f"{spoken_prefix} [interrupted at {clamped_ms} ms]".strip()

        phantom_ratio = round(max(0.0, 1.0 - kept_units / float(max(1, total_units))), 4)

        for msg in reversed(self.history):
            if msg.get("item_id") == turn["id"]:
                msg["content"] = spoken_prefix
                break

        truncate_event: dict[str, Any] = {
            "type": "conversation.item.truncate",
            "item_id": turn["id"],
            "content_index": 0,
            "audio_end_ms": clamped_ms,
            "truncation_mode": mode,
            "kept_units": kept_units,
            "total_units": total_units,
            "phantom_ratio": phantom_ratio,
            "event_id": event_id,
            "deduplicated": False,
        }
        self.pending_truncations.append(truncate_event)
        if event_id is not None:
            self.seen_event_ids.add(event_id)
            self.event_results[event_id] = dict(truncate_event)
        return truncate_event


if __name__ == "__main__":
    text = "您的订单 42 is out for delivery and should arrive tomorrow between nine and eleven."
    timings = synthesize_word_timings(text)
    ctrl = PhantomRollbackController()
    ctrl.start_turn("turn_001", text, total_ms=timings[-1].end_ms, word_timings=timings)
    ev1 = ctrl.on_barge_in(played_ms=900, item_id="turn_001", event_id="evt_barge_01")
    ev2 = ctrl.on_barge_in(played_ms=900, item_id="turn_001", event_id="evt_barge_01")
    assert ev1 is not None and ev1["truncation_mode"] == "word_timestamps"
    assert ev2 is not None and ev2["deduplicated"] is True
    assert ctrl.generation_id == 1
    print(
        json.dumps(
            {
                "generation_id": ctrl.generation_id,
                "first_event": ev1,
                "duplicate_event": ev2,
                "trimmed_assistant_turn": ctrl.history[-1]["content"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
