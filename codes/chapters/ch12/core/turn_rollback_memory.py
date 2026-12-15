"""Pure-NumPy barge-in context rollback, Gander TaskLedger generation fence,
sub-100 ms speculative memory prefetch, and dual-channel stereo forensics for Ch. 12.

Textbook anchors: Chapter 12 (§12.1.3, §12.3.1–§12.3.2, §12.5.1–§12.5.2),
Equations (12-1)–(12-2), (12-10)–(12-11), and (12-19)–(12-21).

Epistemic scope:
  - [Exact Algorithm]: Played-millisecond / Twilio-mark context rollback (Eq. 12-10, 12-11),
    non-blocking tool scheduling (`INTERRUPT`/`WHEN_IDLE`/`SILENT`, §12.3.1),
    Gander Cerebellum-Brain 3-primitive TaskLedger & generation fence (Eq. 12-1, 12-2),
    analytical speculative memory prefetch expectation (Eq. 12-19),
    backchannel/barge-in confusion matrix (Eq. 12-20), and edge dual-channel stereo
    referee clock forensics (Eq. 12-21).
  - [Mechanistic Toy]: Monte Carlo log-normal memory prefetch validation (`simulate_memory_budget`)
    and 4-tier QA failure-class coverage matrix (`evaluate_qa_pyramid_coverage`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal, Sequence

import numpy as np

from codes.chapters.ch11.core.vad_eot_hangover import word_is_heard


# ---------------------------------------------------------------------------
# 1. Barge-In Played-Millisecond Context Rollback (OpenAI truncate / Twilio mark)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WordTimestamp:
    """Word or token span aligned to rendered downlink audio milliseconds."""

    word: str
    start_ms: float
    end_ms: float
    mark_id: str = ""

    def __post_init__(self) -> None:
        if self.start_ms < 0.0 or self.end_ms < self.start_ms:
            raise ValueError("word timestamps must satisfy 0 <= start_ms <= end_ms")


def truncate_context_on_barge_in(
    words: Sequence[WordTimestamp],
    played_ms: float,
    *,
    mode: Literal["audio_end_ms", "twilio_mark"] = "audio_end_ms",
    acked_marks: set[str] | None = None,
    min_word_coverage: float = 0.5,
    written_indices: Sequence[int] | None = None,
) -> dict[str, object]:
    """[Exact Algorithm] Roll back assistant transcript to what the user acoustically heard (Ch. 12 §12.3.2, Eq. 12-10–12-11).

    Why needed: TTS runs faster than real time (RTF ~ 0.15), so several seconds of unplayed text
    already sit in the LLM history at barge-in; failing to truncate causes "phantom context" hallucinations.
    - mode="audio_end_ms" (OpenAI Realtime `conversation.item.truncate`): keeps words whose
      audible played fraction meets `min_word_coverage` (default 50% of word duration heard).
    - mode="twilio_mark" (Twilio Media Streams `clear` + `mark`): keeps only segments whose
      `mark_id` was explicitly acknowledged as played before the `clear` command.
    The waste ratio is undefined (None) when no characters were heard.
    """
    if not words:
        raise ValueError("words must be non-empty")
    if played_ms < 0.0:
        raise ValueError("played_ms must be non-negative")

    heard_indices: list[int] = []
    heard_words: list[str] = []
    unheard_words: list[str] = []
    total_chars_gen = sum(len(w.word) for w in words)
    heard_chars = 0

    for idx, w in enumerate(words):
        if mode == "twilio_mark":
            is_heard = bool(acked_marks and w.mark_id and w.mark_id in acked_marks)
        else:
            is_heard = word_is_heard(w.start_ms, w.end_ms, played_ms, min_word_coverage)

        if is_heard:
            heard_indices.append(idx)
            heard_words.append(w.word)
            heard_chars += len(w.word)
        else:
            unheard_words.append(w.word)

    total_audio_ms = max(w.end_ms for w in words)
    naive_phantom_words = len(unheard_words)
    naive_phantom_ratio = naive_phantom_words / len(words)
    # TTS billing waste = (synthesized - heard) / heard
    tts_waste_ratio = (total_chars_gen - heard_chars) / heard_chars if heard_chars else None

    return {
        "mode": mode,
        "played_ms": played_ms,
        "total_audio_ms": total_audio_ms,
        "generated_word_count": len(words),
        "heard_word_count": len(heard_words),
        "unheard_word_count": len(unheard_words),
        "heard_text": " ".join(heard_words),
        "discarded_text": " ".join(unheard_words),
        "naive_phantom_ratio": naive_phantom_ratio,
        "heard_indices": heard_indices,
        # Audit the caller's actual history by token position (words may repeat).
        "rollback_phantom_words": None if written_indices is None else len(
            set(written_indices).intersection(set(range(len(words))) - set(heard_indices))
        ),
        "chars_generated": total_chars_gen,
        "chars_heard": heard_chars,
        "tts_barge_in_waste_ratio": tts_waste_ratio,
    }


class PlaybackSyncTracker:
    """[Exact Algorithm] Tracks faster-than-real-time TTS buffer generation vs. client playout (Ch. 12 §12.3.2, Eq. 12-10–12-11)."""

    def __init__(self, tts_rtf: float = 0.15) -> None:
        if tts_rtf <= 0.0:
            raise ValueError("tts_rtf must be positive")
        self.tts_rtf = tts_rtf
        self.generated_audio_ms = 0.0
        self.played_audio_ms = 0.0
        self.words: list[WordTimestamp] = []
        self.acked_marks: set[str] = set()
        self.cleared = False

    def push_synthesized_words(self, words: Sequence[WordTimestamp]) -> float:
        """Register synthesized words buffered ahead of playout; returns synthesis wall time (ms)."""
        if self.cleared:
            raise RuntimeError("start a new PlaybackSyncTracker for the next reply")
        # One acknowledgement covers only the words already registered for that mark.
        # Reject the entire batch before changing the queue or synthesis clock.
        batch = tuple(words)
        if any(w.mark_id in self.acked_marks for w in batch):
            raise ValueError("cannot extend an acknowledged playback mark")
        self.words.extend(batch)
        end_ms = max((w.end_ms for w in self.words), default=0.0)
        delta_ms = max(0.0, end_ms - self.generated_audio_ms)
        self.generated_audio_ms = end_ms
        return delta_ms * self.tts_rtf

    def advance_playout(self, elapsed_ms: float) -> list[str]:
        """Advance client playback clock and acknowledge any fully played Twilio chunk marks."""
        if self.cleared:
            return []
        self.played_audio_ms = min(self.generated_audio_ms, self.played_audio_ms + max(0.0, elapsed_ms))
        mark_end_ms: dict[str, float] = {}
        for w in self.words:
            if w.mark_id:
                mark_end_ms[w.mark_id] = max(mark_end_ms.get(w.mark_id, 0.0), w.end_ms)
        newly_acked: list[str] = []
        for mid, m_end in mark_end_ms.items():
            if m_end <= self.played_audio_ms and mid not in self.acked_marks:
                self.acked_marks.add(mid)
                newly_acked.append(mid)
        return newly_acked

    def handle_barge_in(
        self,
        *,
        mode: Literal["audio_end_ms", "twilio_mark"] = "audio_end_ms",
    ) -> dict[str, object]:
        """Close this reply. Both readout policies use the same frozen cursor."""
        self.cleared = True
        unplayed_buffered_ms = max(0.0, self.generated_audio_ms - self.played_audio_ms)
        res = truncate_context_on_barge_in(
            self.words,
            self.played_audio_ms,
            mode=mode,
            acked_marks=self.acked_marks,
        )
        res["unplayed_buffered_ms"] = unplayed_buffered_ms
        return res


# ---------------------------------------------------------------------------
# 2. Asynchronous Non-Blocking Tool Calling & Filler Orchestration
# ---------------------------------------------------------------------------

SchedulingPolicy = Literal["INTERRUPT", "WHEN_IDLE", "SILENT"]


@dataclass
class PendingToolCall:
    call_id: str
    name: str
    started_ms: float
    scheduling: SchedulingPolicy
    filler_threshold_ms: float = 1500.0
    filler_emitted: bool = False
    completed: bool = False
    cancelled: bool = False


class NonBlockingToolScheduler:
    """[Exact Algorithm] Non-blocking async tool callbacks (`INTERRUPT`/`WHEN_IDLE`/`SILENT`) & timeout fillers (Ch. 12 §12.3.1)."""

    def __init__(self) -> None:
        self.agent_speaking: bool = False
        self.active_calls: dict[str, PendingToolCall] = {}
        self.deferred_announcements: list[dict[str, object]] = []
        self.silent_context_updates: list[dict[str, object]] = []
        self.event_log: list[dict[str, object]] = []

    def start_tool(
        self,
        call_id: str,
        name: str,
        now_ms: float,
        scheduling: SchedulingPolicy = "WHEN_IDLE",
        filler_threshold_ms: float = 1500.0,
    ) -> None:
        if call_id in self.active_calls:
            raise ValueError("call_id must be unique within the scheduler")
        self.active_calls[call_id] = PendingToolCall(
            call_id=call_id,
            name=name,
            started_ms=now_ms,
            scheduling=scheduling,
            filler_threshold_ms=filler_threshold_ms,
        )
        self.event_log.append({"t_ms": now_ms, "event": "tool_started", "call_id": call_id, "scheduling": scheduling})

    def poll_filler(self, now_ms: float) -> list[str]:
        """Emit timeout holding phrase if an async tool exceeds filler_threshold_ms."""
        emitted: list[str] = []
        for call in self.active_calls.values():
            if not call.completed and not call.cancelled and not call.filler_emitted:
                if (now_ms - call.started_ms) >= call.filler_threshold_ms:
                    call.filler_emitted = True
                    emitted.append(call.call_id)
                    self.event_log.append({"t_ms": now_ms, "event": "filler_emitted", "call_id": call.call_id})
        return emitted

    def resolve_tool(self, call_id: str, now_ms: float, payload: str) -> str:
        """Apply INTERRUPT / WHEN_IDLE / SILENT scheduling upon async tool return."""
        call = self.active_calls[call_id]
        if call.completed:
            return "ignored_completed"
        if call.cancelled:
            self.event_log.append({"t_ms": now_ms, "event": "tool_ignored_cancelled", "call_id": call_id})
            return "ignored_cancelled"
        call.completed = True

        if call.scheduling == "SILENT":
            self.silent_context_updates.append({"call_id": call_id, "t_ms": now_ms, "payload": payload})
            self.event_log.append({"t_ms": now_ms, "event": "context_silent_absorb", "call_id": call_id})
            return "absorbed_silently"

        if call.scheduling == "INTERRUPT":
            self.agent_speaking = True
            self.event_log.append({"t_ms": now_ms, "event": "speech_interrupted_announce", "call_id": call_id})
            return "announced_immediately"

        # WHEN_IDLE
        if self.agent_speaking:
            self.deferred_announcements.append({"call_id": call_id, "t_ms": now_ms, "payload": payload})
            self.event_log.append({"t_ms": now_ms, "event": "queued_until_idle", "call_id": call_id})
            return "queued_until_idle"
        self.agent_speaking = True
        self.event_log.append({"t_ms": now_ms, "event": "announced_idle", "call_id": call_id})
        return "announced_immediately"

    def finish_current_utterance(self, now_ms: float) -> list[dict[str, object]]:
        """Flush queued WHEN_IDLE results once the agent's current utterance ends."""
        self.agent_speaking = False
        flushed = list(self.deferred_announcements)
        self.deferred_announcements.clear()
        for item in flushed:
            self.event_log.append({"t_ms": now_ms, "event": "deferred_flushed", "call_id": item["call_id"]})
        return flushed

    def cancel_all_on_barge_in(self, now_ms: float) -> int:
        cancelled_n = 0
        for call in self.active_calls.values():
            if not call.completed and not call.cancelled:
                call.cancelled = True
                cancelled_n += 1
        self.deferred_announcements.clear()
        self.agent_speaking = False
        self.event_log.append({"t_ms": now_ms, "event": "barge_in_cancelled", "count": cancelled_n})
        return cancelled_n


# ---------------------------------------------------------------------------
# 3. Gander (arXiv:2609.08977) Cerebellum-Brain TaskLedger & Generation Fence
# ---------------------------------------------------------------------------

TaskReferenceAction = Literal["change", "stop", "reply"]
ResolveKind = Literal["target", "ambiguous", "no_such_task", "all"]
CerebellumControl = Literal["listen", "speak", "interrupt"]


@dataclass(frozen=True)
class ActiveTask:
    task_id: str
    name: str


@dataclass(frozen=True)
class ResolveOutcome:
    kind: ResolveKind
    task_id: str | None = None
    candidates: tuple[str, ...] = field(default_factory=tuple)
    terminal: bool = False


def resolve_task_target(
    action: TaskReferenceAction,
    ref: str | None,
    active: Sequence[ActiveTask],
    recent: Sequence[ActiveTask] = (),
) -> ResolveOutcome:
    """[Exact Algorithm] Deterministic task-reference resolver mirroring Gander's front-brain contract (Ch. 12 §12.1.3)."""
    if action not in {"change", "stop", "reply"}:
        raise ValueError(f"unsupported action: {action!r}")
    norm_ref = (ref or "").strip()
    if norm_ref in {"all", "全部", "所有", "都"}:
        if not active:
            return ResolveOutcome("no_such_task")
        return ResolveOutcome("all")
    if norm_ref:
        matches = [t for t in active if t.name == norm_ref]
        if len(matches) == 1:
            return ResolveOutcome("target", task_id=matches[0].task_id)
        if len(matches) > 1:
            return ResolveOutcome("ambiguous", candidates=tuple(t.name for t in matches))
        recent_matches = [t for t in recent if t.name == norm_ref]
        if len(recent_matches) == 1:
            return ResolveOutcome("target", task_id=recent_matches[0].task_id, terminal=True)
        if len(recent_matches) > 1:
            return ResolveOutcome("ambiguous", candidates=tuple(t.name for t in recent_matches))
        return ResolveOutcome("no_such_task")

    if not active:
        return ResolveOutcome("no_such_task")
    if len(active) == 1:
        return ResolveOutcome("target", task_id=active[0].task_id)
    return ResolveOutcome("ambiguous", candidates=tuple(t.name for t in active))


@dataclass
class TaskRecord:
    task_id: str
    name: str
    objective: str
    current_generation: int = 1
    status: Literal["running", "awaiting_permission", "completed", "cancelled"] = "running"
    pending_permission: str | None = None
    fork_runs: list[str] = field(default_factory=list)
    # run_id -> (generation, read_only)
    runs: dict[str, tuple[int, bool]] = field(default_factory=dict)
    seen_events: set[tuple[str, str]] = field(default_factory=set)
    finished_runs: set[str] = field(default_factory=set)
    fork_deliveries: list[dict[str, object]] = field(default_factory=list)
    deliveries: list[dict[str, object]] = field(default_factory=list)
    fenced_stale_results: list[dict[str, object]] = field(default_factory=list)
    permission_count: int = 0

    @property
    def pending_permission_id(self) -> str | None:
        if self.pending_permission is None:
            return None
        return f"{self.task_id}:{self.current_generation}:{self.permission_count}"


class GanderTaskLedger:
    """[Exact Algorithm] Execution-generation fenced ledger for Gander's Cerebellum-Brain architecture (Ch. 12 §12.1.3, Eq. 12-2).

    Enforces the 3 front-brain operations (`task_start`, `task_send` main/fork, `task_resolve`)
    and strictly fences stale async Brain results whose `run_generation != current_generation`
    or whose task was cancelled — preventing late tool completions from corrupting steered state.
    """

    def __init__(self) -> None:
        self.tasks: dict[str, TaskRecord] = {}
        self.recent_terminal: list[ActiveTask] = []
        self._seq: int = 0
        self._run_seq: int = 0

    def _active_slate(self) -> list[ActiveTask]:
        return [
            ActiveTask(t.task_id, t.name)
            for t in self.tasks.values()
            if t.status in {"running", "awaiting_permission"}
        ]

    def _record_terminal(self, task: ActiveTask) -> None:
        """Append a terminal task to recent_terminal deduplicated by task_id."""
        if not any(existing.task_id == task.task_id for existing in self.recent_terminal):
            self.recent_terminal.append(task)

    def task_start(self, name: str, objective: str) -> dict[str, object]:
        """Create a new background Brain task at generation = 1."""
        self._seq += 1
        self._run_seq += 1
        tid = f"task_{self._seq}"
        rid = f"run_{self._run_seq}"
        rec = TaskRecord(task_id=tid, name=name, objective=objective, current_generation=1)
        rec.runs[rid] = (1, False)
        self.tasks[tid] = rec
        return {"op": "task_start", "task_id": tid, "run_id": rid, "generation": 1}

    def task_send(
        self,
        ref: str | None,
        payload: str,
        *,
        mode: Literal["main", "fork"] = "main",
    ) -> dict[str, object]:
        """Steer primary execution (`main`: bumps generation fence) or spawn read-only `fork`."""
        outcome = resolve_task_target("change", ref, self._active_slate(), self.recent_terminal)
        if outcome.kind != "target" or outcome.task_id is None:
            return {"op": "task_send", "status": outcome.kind, "candidates": outcome.candidates}
        rec = self.tasks[outcome.task_id]
        if outcome.terminal or rec.status in {"completed", "cancelled"}:
            return {
                "op": "task_send",
                "status": "task_terminal",
                "task_id": rec.task_id,
                "task_status": rec.status,
                "generation": rec.current_generation,
            }
        self._run_seq += 1
        rid = f"run_{self._run_seq}"

        if mode == "fork":
            # Read-only side inquiry MUST NOT bump primary generation or supersede primary run
            rec.fork_runs.append(rid)
            rec.runs[rid] = (rec.current_generation, True)
            return {
                "op": "task_send",
                "mode": "fork",
                "status": "ok",
                "task_id": rec.task_id,
                "run_id": rid,
                "generation": rec.current_generation,
                "fork_count": len(rec.fork_runs),
            }

        # mode == "main": update objective and advance execution generation fence
        rec.runs[rid] = (rec.current_generation + 1, False)
        rec.objective = f"{rec.objective} | {payload}"
        rec.current_generation += 1
        rec.status = "running"
        rec.pending_permission = None
        return {
            "op": "task_send",
            "mode": "main",
            "status": "ok",
            "task_id": rec.task_id,
            "run_id": rid,
            "generation": rec.current_generation,
        }

    def request_permission(self, task_id: str, prompt: str, *, run_generation: int | None = None) -> str:
        """Bind the request to its originating generation, implicit only before the first redirect."""
        rec = self.tasks[task_id]
        if rec.status in {"cancelled", "completed"}:
            raise RuntimeError("cannot request permission for a terminal task")
        if run_generation is None and rec.current_generation != 1:
            raise RuntimeError("run_generation is required after a redirect")
        if run_generation is not None and run_generation != rec.current_generation:
            raise RuntimeError("cannot request permission for a stale generation")
        rec.permission_count += 1
        rec.status = "awaiting_permission"
        rec.pending_permission = prompt
        request_id = rec.pending_permission_id
        assert request_id is not None
        return request_id

    def task_resolve(
        self,
        ref: str | None,
        *,
        resolution: Literal["cancel", "approve", "deny"],
        request_id: str | None = None,
    ) -> dict[str, object]:
        """Cancel an active task (advancing fence) or resolve a pending permission gate."""
        action: TaskReferenceAction = "stop" if resolution == "cancel" else "reply"
        outcome = resolve_task_target(action, ref, self._active_slate(), self.recent_terminal)
        if outcome.kind == "all" and resolution == "cancel":
            cancelled_ids: list[str] = []
            for active in self._active_slate():
                rec = self.tasks[active.task_id]
                rec.status = "cancelled"
                rec.pending_permission = None
                rec.current_generation += 1
                self._record_terminal(active)
                cancelled_ids.append(active.task_id)
            return {"op": "task_resolve", "status": "cancelled_all", "task_ids": cancelled_ids}

        if outcome.kind != "target" or outcome.task_id is None:
            return {"op": "task_resolve", "status": outcome.kind, "candidates": outcome.candidates}

        rec = self.tasks[outcome.task_id]
        if outcome.terminal or rec.status in {"completed", "cancelled"}:
            return {
                "op": "task_resolve",
                "status": "task_terminal",
                "task_id": rec.task_id,
                "task_status": rec.status,
                "generation": rec.current_generation,
            }
        if resolution == "cancel":
            rec.status = "cancelled"
            rec.pending_permission = None
            rec.current_generation += 1
            self._record_terminal(ActiveTask(rec.task_id, rec.name))
            return {"op": "task_resolve", "status": "cancelled", "task_id": rec.task_id, "generation": rec.current_generation}
        if rec.status != "awaiting_permission" or rec.pending_permission_id is None:
            return {"op": "task_resolve", "status": "no_pending_permission", "task_id": rec.task_id}
        if request_id is None:
            # A legacy reply is unambiguous only for the first request in its
            # reference scope, including past tasks that reused the same name.
            named = (ref or "").strip()
            issued = sum(t.permission_count for t in self.tasks.values() if not named or t.name == named)
            if issued != 1:
                return {"op": "task_resolve", "status": "request_id_required", "task_id": rec.task_id}
        elif request_id != rec.pending_permission_id:
            return {"op": "task_resolve", "status": "stale_permission", "task_id": rec.task_id}
        if resolution == "approve":
            rec.status = "running"
            rec.pending_permission = None
            return {"op": "task_resolve", "status": "approved", "task_id": rec.task_id, "generation": rec.current_generation}
        # deny -> cancel cleanly and advance fence
        rec.status = "cancelled"
        rec.pending_permission = None
        rec.current_generation += 1
        self._record_terminal(ActiveTask(rec.task_id, rec.name))
        return {"op": "task_resolve", "status": "denied_and_cancelled", "task_id": rec.task_id, "generation": rec.current_generation}

    def deliver_worker_result(
        self,
        task_id: str,
        run_generation: int,
        payload: str,
        *,
        is_final: bool = True,
        is_fork: bool = False,
        run_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, object]:
        """Apply execution-generation fencing to incoming asynchronous Brain results."""
        rec = self.tasks[task_id]
        if rec.status == "cancelled":
            entry = {"task_id": task_id, "run_generation": run_generation, "reason": "task_cancelled", "payload": payload}
            rec.fenced_stale_results.append(entry)
            return {"accepted": False, "reason": "task_cancelled"}

        if not is_fork and run_generation != rec.current_generation:
            entry = {
                "task_id": task_id,
                "run_generation": run_generation,
                "current_generation": rec.current_generation,
                "reason": "stale_generation_fenced",
                "payload": payload,
            }
            rec.fenced_stale_results.append(entry)
            return {"accepted": False, "reason": "stale_generation_fenced"}

        # Legacy calls may omit a run ID only when the branch is unambiguous.
        scope = (run_generation, is_fork)
        if run_id is None:
            matches = [rid for rid, registration in rec.runs.items() if registration == scope]
            if len(matches) != 1:
                return {"accepted": False, "reason": "unknown_or_ambiguous_run"}
            run_id = matches[0]
        if rec.runs.get(run_id) != scope:
            return {"accepted": False, "reason": "run_mismatch"}
        if run_id in rec.finished_runs or (not is_fork and rec.status == "completed"):
            return {"accepted": False, "reason": "run_finished"}
        if not is_fork and rec.status == "awaiting_permission":
            return {"accepted": False, "reason": "awaiting_permission"}
        if event_id is not None:
            key = (run_id, event_id)
            if key in rec.seen_events:
                return {"accepted": False, "reason": "duplicate_event"}
            rec.seen_events.add(key)
        if is_final:
            rec.finished_runs.add(run_id)
        delivery = {"run_id": run_id, "event_id": event_id, "run_generation": run_generation,
                    "is_fork": is_fork, "is_final": is_final, "payload": payload}
        (rec.fork_deliveries if is_fork else rec.deliveries).append(delivery)
        if is_final and not is_fork:
            rec.status = "completed"
            rec.pending_permission = None
            self._record_terminal(ActiveTask(rec.task_id, rec.name))
        return {"accepted": True, "reason": "delivered", "task_status": rec.status}


GANDER_CONTROL_VALUES: tuple[str, ...] = ("listen", "speak", "interrupt")


@dataclass(frozen=True)
class GanderChunk:
    """One 1-second Gander chunk: control token plus the model-chosen $N_t$ text tokens.

    Paper anchor: Gander (arXiv:2609.08977v3, §3.3.2). Each chunk is the flattened
    concatenation of three time-aligned segments: visual/audio tokens observed in the
    window, a predicted control token, and $N_t$ text tokens where $N_t$ is chosen by
    the model and may be zero. Tool calls use dedicated special tokens on a bypass and
    are not a fourth control value.
    """

    control: Literal["listen", "speak", "interrupt"]
    n_text_tokens: int = 0

    def __post_init__(self) -> None:
        if self.control not in GANDER_CONTROL_VALUES:
            raise ValueError(f"control must be one of {GANDER_CONTROL_VALUES}, got {self.control!r}")
        if self.n_text_tokens < 0:
            raise ValueError("n_text_tokens must be non-negative")
        if self.control != "speak" and self.n_text_tokens != 0:
            raise ValueError("listen/interrupt chunks carry no text tokens")


def chunk_structure(chunks: Sequence[GanderChunk]) -> dict[str, float]:
    """[Exact Accounting] Count Gander control values and $N_t$ over a chunk trace (Eq. 12-1).

    There is no fixed text-to-speech expansion ratio: $N_t$ is model-chosen per chunk
    (and may be zero), so only the trace's own counts are meaningful. Tool calls are
    excluded because they travel on a dedicated special-token bypass.
    """
    if not chunks:
        raise ValueError("chunk trace must contain at least one 1-second chunk")
    listen_chunks = sum(1 for c in chunks if c.control == "listen")
    speak_chunks = sum(1 for c in chunks if c.control == "speak")
    interrupt_chunks = sum(1 for c in chunks if c.control == "interrupt")
    text_total = sum(c.n_text_tokens for c in chunks)
    return {
        "n_chunks": float(len(chunks)),
        "duration_s": float(len(chunks)),
        "listen_chunks": float(listen_chunks),
        "speak_chunks": float(speak_chunks),
        "interrupt_chunks": float(interrupt_chunks),
        "text_tokens_total": float(text_total),
        "zero_text_chunks": float(sum(1 for c in chunks if c.n_text_tokens == 0)),
        "mean_text_tokens_per_speak_chunk": float(text_total / speak_chunks) if speak_chunks else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Sub-100 ms Hybrid Persistent Memory & Speculative Prefetch Model
# ---------------------------------------------------------------------------

class SpeculativeMemoryPrefetcher:
    """[Exact Algorithm] Closed-form expected critical-path wait for partial-STT speculative memory prefetch (Ch. 12 §12.5.1, Eq. 12-19)."""

    def __init__(
        self,
        *,
        query_latency_ms: float = 155.0,
        query_sigma_ln: float = 0.25,
        edge_kv_ms: float = 4.0,
        ram_hit_read_ms: float = 1.0,
    ) -> None:
        self.query_latency_ms = query_latency_ms
        self.query_sigma_ln = query_sigma_ln
        self.edge_kv_ms = edge_kv_ms
        self.ram_hit_read_ms = ram_hit_read_ms

    def analytical_effective_wait(self, lead_time_ms: float, hit_rate: float) -> dict[str, float]:
        """Exact closed-form expected critical-path wait under speculative partial-STT prefetch.

        L_eff = p_hit * max(ram_hit_read_ms, L_query - T_lead) + (1 - p_hit) * L_query
        """
        if not (0.0 <= hit_rate <= 1.0):
            raise ValueError("hit_rate must lie in [0, 1]")
        wait_on_hit = max(self.ram_hit_read_ms, self.query_latency_ms - max(0.0, lead_time_ms))
        wait_on_miss = self.query_latency_ms
        expected_wait = hit_rate * wait_on_hit + (1.0 - hit_rate) * wait_on_miss
        return {
            "sync_query_ms": self.query_latency_ms,
            "lead_time_ms": lead_time_ms,
            "hit_rate": hit_rate,
            "wait_on_hit_ms": wait_on_hit,
            "expected_wait_ms": expected_wait,
            "latency_saved_ms": self.query_latency_ms - expected_wait,
            "within_100ms_budget": 1.0 if expected_wait < 100.0 else 0.0,
        }


    def lognormal_wait(self, lead_time_ms: float, hit_rate: float) -> dict[str, float]:
        """Mean wait and strict 100 ms completion probability for independent hits."""
        q, sigma, floor = self.query_latency_ms, self.query_sigma_ln, self.ram_hit_read_ms
        if not 0 <= hit_rate <= 1 or q <= 0 or sigma < 0 or lead_time_ms < 0 or floor <= 0:
            raise ValueError("invalid prefetch parameters")
        miss = 1 - hit_rate
        if sigma == 0:
            hit = max(floor, q - lead_time_ms)
            probability = hit_rate * (hit < 100) + miss * (q < 100)
            mean = q
        else:
            def tail(z: float) -> float:
                return 0.5 * math.erfc(z / math.sqrt(2))
            threshold = floor + lead_time_ms
            z = math.log(threshold / q) / sigma
            mean = q * math.exp(sigma**2 / 2)
            hit = floor + mean * tail(z - sigma) - threshold * tail(z)
            probability = miss * tail(math.log(q / 100) / sigma)
            if floor < 100:
                probability += hit_rate * tail(math.log(q / (100 + lead_time_ms)) / sigma)
        return {"expected_wait_ms": hit_rate * hit + miss * mean, "under_100ms_rate": probability}


def simulate_memory_budget(
    *,
    query_median_ms: float = 155.0,
    query_sigma_ln: float = 0.25,
    lead_time_ms: float = 450.0,
    hit_rate: float = 0.85,
    n_turns: int = 5000,
    seed: int = 1016,
) -> dict[str, float]:
    """[Mechanistic Toy] Monte Carlo validation of speculative memory prefetch P50/P95 wait (Ch. 12 §12.5.1, Eq. 12-19)."""
    rng = np.random.default_rng(seed)
    q_lat = rng.lognormal(mean=math.log(query_median_ms), sigma=query_sigma_ln, size=n_turns)  # (N_turns,)
    hits = rng.random(n_turns) < hit_rate  # (N_turns,) bool speculative hit indicator
    wait = np.where(hits, np.maximum(1.0, q_lat - lead_time_ms), q_lat)  # (N_turns,) effective EOT wait (ms)
    return {
        "hit_rate": hit_rate,
        "sync_p50_ms": float(np.percentile(q_lat, 50)),
        "sync_p95_ms": float(np.percentile(q_lat, 95)),
        "prefetch_mean_ms": float(np.mean(wait)),
        "prefetch_p50_ms": float(np.percentile(wait, 50)),
        "prefetch_p95_ms": float(np.percentile(wait, 95)),
        "under_100ms_rate": float(np.mean(wait < 100.0)),
    }


# ---------------------------------------------------------------------------
# 5. 4-Tier Voice QA Pyramid & Dual-Channel Stereo Edge Forensics
# ---------------------------------------------------------------------------

def evaluate_qa_pyramid_coverage() -> dict[str, object]:
    """[Mechanistic Toy] Failure-mode detection coverage across the 4-tier voice QA pyramid (Ch. 12 §12.5.2).

    Failure classes:
      1. tool_schema_logic (JSON args, state machine)
      2. vad_endpoint_bargein (acoustic VAD / backchannel vs barge-in)
      3. codec_packet_loss (G.711 / HFP / 5% UDP loss)
      4. phantom_audio_client_drift (edge jitter buffer & unplayed audio skew)
    """
    tiers = {
        "tier1_text_unit": {"tool_schema_logic": 1, "vad_endpoint_bargein": 0, "codec_packet_loss": 0, "phantom_audio_client_drift": 0},
        "tier2_local_audio_ci": {"tool_schema_logic": 1, "vad_endpoint_bargein": 1, "codec_packet_loss": 0, "phantom_audio_client_drift": 0},
        "tier3_caller_sim": {"tool_schema_logic": 1, "vad_endpoint_bargein": 1, "codec_packet_loss": 1, "phantom_audio_client_drift": 0},
        "tier4_edge_stereo_replay": {"tool_schema_logic": 1, "vad_endpoint_bargein": 1, "codec_packet_loss": 1, "phantom_audio_client_drift": 1},
    }
    coverage_pct = {k: round(100.0 * sum(v.values()) / len(v), 1) for k, v in tiers.items()}
    return {"matrix": tiers, "coverage_pct": coverage_pct}


def evaluate_backchannel_bargein_confusion(
    backchannel_scores: Sequence[float],
    bargein_scores: Sequence[float],
    threshold: float,
) -> dict[str, float]:
    """[Exact Algorithm] False-stop rate on backchannels vs. miss rate on true barge-ins (Ch. 12 §12.5.2, Eq. 12-20)."""
    bc = np.asarray(backchannel_scores, dtype=np.float64)  # (N_bc,)
    bi = np.asarray(bargein_scores, dtype=np.float64)  # (N_bi,)
    if bc.size == 0 or bi.size == 0:
        raise ValueError("score arrays must be non-empty")
    false_stop_rate = float(np.mean(bc >= threshold))
    true_stop_rate = float(np.mean(bi >= threshold))
    miss_stop_rate = 1.0 - true_stop_rate
    balanced_acc = 0.5 * ((1.0 - false_stop_rate) + true_stop_rate)
    return {
        "threshold": threshold,
        "backchannel_false_stop_rate": false_stop_rate,
        "bargein_true_stop_rate": true_stop_rate,
        "bargein_miss_rate": miss_stop_rate,
        "balanced_accuracy": balanced_acc,
    }


def analyze_dual_channel_stereo(
    ch0_user: np.ndarray,
    ch1_agent: np.ndarray,
    *,
    sample_rate: int = 16000,
    hop_ms: float = 10.0,
    energy_threshold_rms: float = 0.03,
    server_reported_v2v_ms: float | None = None,
) -> dict[str, object]:
    """[Exact Algorithm] Energy-based referee clock over edge dual-channel stereo Ch0/Ch1 (Ch. 12 §12.5.2, Eq. 12-21).

    Why server OTel spans under-report V2V: server telemetry stops when audio bytes leave the
    backend, missing downlink RTT + jitter buffer + OS speaker queue; independent edge stereo
    recording exposes the exact `edge_blindspot_ms` discrepancy.
    """
    u = np.asarray(ch0_user, dtype=np.float64)  # (N,) Ch0 user mic track
    a = np.asarray(ch1_agent, dtype=np.float64)  # (N,) Ch1 agent render track
    n = min(u.size, a.size)
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_frames = n // hop
    if n_frames == 0:
        raise ValueError("stereo signals too short")

    u_act = np.zeros(n_frames, dtype=bool)  # (F,) per-hop user voice activity
    a_act = np.zeros(n_frames, dtype=bool)  # (F,) per-hop agent voice activity
    for i in range(n_frames):
        sl = slice(i * hop, (i + 1) * hop)
        u_act[i] = float(np.sqrt(np.mean(u[sl] ** 2))) >= energy_threshold_rms
        a_act[i] = float(np.sqrt(np.mean(a[sl] ** 2))) >= energy_threshold_rms

    def _extract_spans(act: np.ndarray, min_gap_frames: int = 4) -> list[tuple[float, float]]:
        # Bridge tiny intra-syllable dips <= min_gap_frames
        bridged = act.copy()
        idx = 0
        while idx < bridged.size:
            if not bridged[idx]:
                start = idx
                while idx < bridged.size and not bridged[idx]:
                    idx += 1
                if start > 0 and idx < bridged.size and (idx - start) <= min_gap_frames:
                    bridged[start:idx] = True
            else:
                idx += 1
        spans: list[tuple[float, float]] = []
        in_span = False
        s0 = 0
        for i, val in enumerate(bridged):
            if val and not in_span:
                s0 = i
                in_span = True
            elif not val and in_span:
                spans.append((s0 * hop_ms, i * hop_ms))
                in_span = False
        if in_span:
            spans.append((s0 * hop_ms, bridged.size * hop_ms))
        return spans

    user_spans = _extract_spans(u_act)
    agent_spans = _extract_spans(a_act)
    overlap_frames = int(np.sum(u_act & a_act))
    overlap_ms = overlap_frames * hop_ms

    true_v2v_ms: float | None = None
    if user_spans and agent_spans:
        true_v2v_ms = agent_spans[0][0] - user_spans[0][1]

    barge_in_stop_ms: float | None = None
    if len(user_spans) >= 2 and agent_spans:
        # User turn 2 interrupts Agent turn 1
        u2_start = user_spans[1][0]
        a1_start, a1_end = agent_spans[0]
        if a1_start <= u2_start <= a1_end:
            barge_in_stop_ms = a1_end - u2_start

    edge_blindspot_ms: float | None = None
    if server_reported_v2v_ms is not None and true_v2v_ms is not None:
        edge_blindspot_ms = true_v2v_ms - server_reported_v2v_ms

    return {
        "user_spans_ms": user_spans,
        "agent_spans_ms": agent_spans,
        "true_v2v_ms": true_v2v_ms,
        "barge_in_stop_ms": barge_in_stop_ms,
        "double_talk_overlap_ms": overlap_ms,
        "server_reported_v2v_ms": server_reported_v2v_ms,
        "edge_blindspot_ms": edge_blindspot_ms,
    }
