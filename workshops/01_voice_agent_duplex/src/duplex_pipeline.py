"""Workshop 1: Two-processor full-duplex pipeline with non-blocking MCP.

Decoupled upstream/downstream processor topology:
- Upstream ``BargeInFenceProcessor`` (placed BEFORE the LLM) intercepts
  ``InterruptionFrame`` immediately, deduplicates by ``event_id``, invalidates
  in-flight MCP calls, drops stale filler frames, and truncates ``LLMContext``.
- Downstream ``AssistantTurnAssembler`` (placed BETWEEN the LLM and TTS)
  observes streamed ``LLMTextFrame`` chunks, assembles each turn with
  a unique ``item_id`` and word-level timestamps, registers it with
  ``PhantomRollbackController`` and ``LLMContext``, and forwards the bound
  ``TTSSpeakFrame`` downstream to TTS/output.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
from typing import Any

from .mcp_server_fixture import call_loopback_mcp_tool
from .rollback import (
    GenerationFence,
    PhantomRollbackController,
    WordTiming,
    synthesize_word_timings,
)


@dataclass
class Frame:
    """Base pipeline frame."""


@dataclass
class LLMTextFrame(Frame):
    """Streaming text chunk emitted downstream by the LLM."""

    text: str
    turn_seq: int = 0
    is_final: bool = False


@dataclass
class TTSSpeakFrame(Frame):
    """Whole-turn or filler utterance frame destined for TTS/playback."""

    text: str
    item_id: str | None = None
    word_timings: list[WordTiming] = field(default_factory=list)
    total_ms: int = 0
    filler_generation: int | None = None


@dataclass
class InterruptionFrame(Frame):
    """Client barge-in signal carrying playback clock and unique event ID."""

    item_id: str | None = None
    played_ms: int | None = None
    event_id: str | None = None


@dataclass
class LLMContext:
    """Minimal conversation context shared across upstream and downstream processors."""

    messages: list[dict[str, Any]] = field(default_factory=list)


class FrameProcessor:
    """Async composable processor mirroring Pipecat's linear frame topology."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._next: FrameProcessor | None = None

    def link(self, nxt: FrameProcessor) -> FrameProcessor:
        self._next = nxt
        return nxt

    async def push_frame(self, frame: Frame) -> None:
        if self._next is not None:
            await self._next.process_frame(frame)

    async def process_frame(self, frame: Frame) -> None:
        await self.push_frame(frame)


class NonBlockingMCPBridge:
    """Dispatches local/remote MCP calls with spoken heartbeats and generation fencing."""

    def __init__(
        self,
        url: str,
        fence: GenerationFence,
        rollback: PhantomRollbackController,
        *,
        first_filler_delay_s: float = 0.35,
        repeat_filler_delay_s: float = 3.0,
        timeout_s: float = 8.0,
    ) -> None:
        self.url = url
        self.fence = fence
        self.rollback = rollback
        self.first_filler_delay_s = first_filler_delay_s
        self.repeat_filler_delay_s = repeat_filler_delay_s
        self.timeout_s = timeout_s
        self.pipeline_entry: FrameProcessor | None = None
        self.emitted_fillers: list[tuple[int, str]] = []
        self._seen_barge_events: set[str] = set()

    def on_user_barge_in(
        self,
        played_ms: int | None = None,
        *,
        item_id: str | None = None,
        event_id: str | None = None,
    ) -> tuple[int, dict[str, Any] | None, bool]:
        """Truncate phantom context and bump epoch once per unique ``event_id``.

        Returns ``(generation_id, truncate_event, deduplicated)``.
        """
        if event_id is not None and event_id in self._seen_barge_events:
            cached = self.rollback.event_results.get(event_id)
            return self.fence.gen, (dict(cached, deduplicated=True) if cached else None), True

        if event_id is not None:
            self._seen_barge_events.add(event_id)

        if not item_id or item_id not in self.rollback.turns or type(played_ms) is not int or played_ms < 0:
            # Trusted interruption before first audio frame still invalidates in-flight tools.
            new_gen = self.fence.bump()
            self.rollback.generation_id = new_gen
            return new_gen, None, False

        truncate_event = self.rollback.on_barge_in(
            played_ms=played_ms,
            item_id=item_id,
            event_id=event_id,
        )
        if truncate_event is None:
            return self.fence.gen, None, False
        new_gen = self.fence.bump()
        self.rollback.generation_id = new_gen
        return new_gen, truncate_event, False

    async def _invoke(self, tool_name: str, args: dict[str, Any]) -> str:
        return await asyncio.to_thread(
            call_loopback_mcp_tool,
            self.url,
            tool_name,
            args,
            timeout_s=self.timeout_s,
        )

    async def _heartbeat(self, tool_task: asyncio.Task[str], call_gen: int) -> None:
        await asyncio.sleep(self.first_filler_delay_s)
        filler = "Checking now."
        while not tool_task.done() and call_gen == self.fence.gen:
            frame = TTSSpeakFrame(text=filler, filler_generation=call_gen)
            if self.pipeline_entry is not None:
                await self.pipeline_entry.process_frame(frame)
            filler = "Still fetching."
            await asyncio.sleep(self.repeat_filler_delay_s)

    async def check_fixture(self) -> dict[str, Any]:
        raw = await asyncio.wait_for(
            self._invoke("lookup_order_status", {"order_id": "demo", "delay_s": 0.0}),
            timeout=self.timeout_s,
        )
        result = json.loads(raw)
        if result.get("order_id") != "demo" or result.get("eta_minutes") != 18:
            raise RuntimeError(f"Unexpected response from order fixture: {result}")
        return result

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        call_gen = self.fence.gen
        tool_task = asyncio.create_task(self._invoke(tool_name, dict(arguments)))
        hb_task = asyncio.create_task(self._heartbeat(tool_task, call_gen))
        outcome, data = "ok", ""
        try:
            data = await asyncio.wait_for(tool_task, timeout=self.timeout_s)
        except asyncio.TimeoutError:
            outcome = "timeout"
        except Exception as exc:
            logging.warning("MCP tool invocation failed: %s", exc)
            outcome = "error"
        finally:
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)

        still_current = call_gen == self.fence.gen
        return {
            "generation_id": call_gen,
            "current_generation": self.fence.gen,
            "outcome": outcome,
            "status": outcome if still_current else "superseded",
            "data": data if still_current and outcome == "ok" else "",
        }


class BargeInFenceProcessor(FrameProcessor):
    """Upstream processor (before LLM) handling barge-in truncation and filler gating."""

    def __init__(
        self,
        bridge: NonBlockingMCPBridge,
        rollback: PhantomRollbackController,
        context: LLMContext,
    ) -> None:
        super().__init__("BargeInFenceProcessor")
        self.bridge = bridge
        self.rollback = rollback
        self.context = context
        self.dropped_fillers: list[str] = []

    def _sync_truncated_assistant_message(self, truncate_event: dict[str, Any]) -> bool:
        item_id = truncate_event.get("item_id")
        history = [m for m in self.rollback.history if m.get("item_id") == item_id]
        targets = [
            m
            for m in self.context.messages
            if m.get("role") == "assistant" and m.get("item_id") == item_id
        ]
        if not item_id or len(history) != 1 or len(targets) != 1:
            logging.warning("Missing or ambiguous playback binding; context unchanged")
            return False
        targets[0]["content"] = history[0]["content"]
        return True

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, TTSSpeakFrame) and frame.filler_generation is not None:
            if frame.filler_generation == self.bridge.fence.gen:
                self.bridge.emitted_fillers.append((frame.filler_generation, frame.text))
                await self.push_frame(frame)
            else:
                self.dropped_fillers.append(frame.text)
            return

        if isinstance(frame, InterruptionFrame):
            _, event, deduplicated = self.bridge.on_user_barge_in(
                played_ms=frame.played_ms,
                item_id=frame.item_id,
                event_id=frame.event_id,
            )
            if event is not None and not deduplicated:
                self._sync_truncated_assistant_message(event)
            await self.push_frame(frame)
            return

        await self.push_frame(frame)


class StreamingLLMStub(FrameProcessor):
    """Pass-through streaming LLM stub for deterministic offline pipeline verification."""

    def __init__(self) -> None:
        super().__init__("StreamingLLMStub")
        self.forwarded_chunks = 0

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, LLMTextFrame):
            self.forwarded_chunks += 1
        await self.push_frame(frame)


class AssistantTurnAssembler(FrameProcessor):
    """Downstream processor (between LLM and TTS) assembling streamed LLM chunks.

    Observes ``LLMTextFrame`` chunks emitted downstream by the LLM, binds each
    completed turn to a unique ``item_id`` and word timings across ``LLMContext``
    and ``PhantomRollbackController``, and emits ``TTSSpeakFrame`` to TTS.
    """

    def __init__(
        self,
        rollback: PhantomRollbackController,
        context: LLMContext,
    ) -> None:
        super().__init__("AssistantTurnAssembler")
        self.rollback = rollback
        self.context = context
        self._buffer: list[str] = []
        self._turn_counter = 0
        self.assembled_turns: list[dict[str, Any]] = []

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, InterruptionFrame):
            # Flush any partial unemitted chunks when interrupted mid-generation.
            self._buffer.clear()
            await self.push_frame(frame)
            return

        if isinstance(frame, LLMTextFrame):
            if frame.text:
                self._buffer.append(frame.text)
            if frame.is_final and self._buffer:
                full_text = "".join(self._buffer).strip()
                self._buffer.clear()
                self._turn_counter += 1
                item_id = f"asst_turn_{self._turn_counter:03d}"
                timings = synthesize_word_timings(full_text)
                total_ms = timings[-1].end_ms if timings else max(400, len(full_text) * 65)

                # Bind identical unique item_id onto both LLMContext message and TTSSpeakFrame.
                self.context.messages.append(
                    {"role": "assistant", "item_id": item_id, "content": full_text}
                )
                self.rollback.start_turn(
                    item_id=item_id,
                    text=full_text,
                    total_ms=total_ms,
                    word_timings=timings,
                )
                speak_frame = TTSSpeakFrame(
                    text=full_text,
                    item_id=item_id,
                    word_timings=timings,
                    total_ms=total_ms,
                )
                self.assembled_turns.append(
                    {
                        "item_id": item_id,
                        "text": full_text,
                        "total_ms": total_ms,
                        "word_count": len(timings),
                    }
                )
                await self.push_frame(speak_frame)
            return

        await self.push_frame(frame)


class PlaybackSinkProcessor(FrameProcessor):
    """Terminal TTS/output sink capturing frames emitted after downstream assembly."""

    def __init__(self) -> None:
        super().__init__("PlaybackSinkProcessor")
        self.spoken_frames: list[TTSSpeakFrame] = []
        self.interruptions: list[InterruptionFrame] = []

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, TTSSpeakFrame):
            self.spoken_frames.append(frame)
        elif isinstance(frame, InterruptionFrame):
            self.interruptions.append(frame)


async def run_duplex_smoke_session(mcp_url: str) -> dict[str, Any]:
    """Run an end-to-end two-processor async duplex session against loopback MCP."""
    fence = GenerationFence()
    rollback = PhantomRollbackController()
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": "Concise bilingual voice assistant. Reply in 1-2 spoken sentences.",
            }
        ]
    )
    bridge = NonBlockingMCPBridge(
        mcp_url,
        fence,
        rollback,
        first_filler_delay_s=0.04,
        repeat_filler_delay_s=0.20,
        timeout_s=4.0,
    )

    upstream = BargeInFenceProcessor(bridge, rollback, context)
    llm_stub = StreamingLLMStub()
    downstream = AssistantTurnAssembler(rollback, context)
    sink = PlaybackSinkProcessor()

    # Exact fixed topology: upstream Fence -> LLM -> downstream Assembler -> TTS/Sink
    upstream.link(llm_stub).link(downstream).link(sink)
    bridge.pipeline_entry = upstream

    fixture_status = await bridge.check_fixture()

    # 1) Stream an assistant reply in 3 chunks through LLM -> AssistantTurnAssembler.
    chunks = [
        LLMTextFrame("您的订单 42 ", turn_seq=1, is_final=False),
        LLMTextFrame("is out for delivery ", turn_seq=1, is_final=False),
        LLMTextFrame("and should arrive tomorrow between nine and eleven.", turn_seq=1, is_final=True),
    ]
    for chunk in chunks:
        await upstream.process_frame(chunk)

    assert len(downstream.assembled_turns) == 1
    active_item_id = downstream.assembled_turns[0]["item_id"]

    # 2) Launch a slow loopback MCP query while the assistant is speaking.
    stale_task = asyncio.create_task(
        bridge.call_tool("lookup_order_status", {"order_id": "42", "delay_s": 0.16})
    )
    await asyncio.sleep(0.08)

    # 3) User barges in at played_ms=900; also deliver a duplicate retry with same event_id.
    await upstream.process_frame(
        InterruptionFrame(item_id=active_item_id, played_ms=900, event_id="evt_barge_001")
    )
    await upstream.process_frame(
        InterruptionFrame(item_id=active_item_id, played_ms=900, event_id="evt_barge_001")
    )
    # Also test a stale filler frame arriving after barge-in is dropped cleanly.
    await upstream.process_frame(TTSSpeakFrame(text="Stale filler", filler_generation=0))

    stale_mcp_result = await stale_task

    # 4) Next turn query on fresh generation epoch succeeds cleanly.
    fresh_mcp_result = await bridge.call_tool(
        "lookup_order_status", {"order_id": "99", "delay_s": 0.01}
    )

    assistant_msg = [m for m in context.messages if m.get("item_id") == active_item_id][0]
    return {
        "topology": [
            upstream.name,
            llm_stub.name,
            downstream.name,
            sink.name,
        ],
        "fixture_check": fixture_status,
        "assembled_turns": downstream.assembled_turns,
        "fillers_emitted": [text for _, text in bridge.emitted_fillers],
        "dropped_stale_fillers": upstream.dropped_fillers,
        "barge_in_generation": fence.gen,
        "truncate_event": rollback.pending_truncations[-1],
        "trimmed_context_message": assistant_msg["content"],
        "stale_mcp_result": stale_mcp_result,
        "fresh_mcp_result": fresh_mcp_result,
        "pipeline_passed": (
            fence.gen == 1
            and stale_mcp_result["status"] == "superseded"
            and fresh_mcp_result["status"] == "ok"
            and "[interrupted at 900 ms]" in assistant_msg["content"]
            and "Stale filler" in upstream.dropped_fillers
        ),
    }


def build_pipecat_pipeline_spec() -> dict[str, Any]:
    """Declarative topology blueprint for Tier-1/2 Pipecat production assembly."""
    return {
        "processors": [
            "transport.input()",
            "DeepgramSTTService",
            "agg.user()  # SileroVADAnalyzer(stop_secs=0.2) + LocalSmartTurnAnalyzerV3",
            "BargeInFenceProcessor  # upstream: intercepts InterruptionFrame & stale fillers",
            "OpenAILLMService  # register lookup_order_status -> NonBlockingMCPBridge",
            "AssistantTurnAssembler  # downstream: assembles LLMTextFrame + word timestamps + item_id",
            "CartesiaTTSService",
            "transport.output()",
            "agg.assistant()",
        ],
        "fix_note": (
            "AssistantTurnAssembler sits between LLM and TTS so streamed LLMTextFrame "
            "chunks receive a stable item_id and word timestamps before playback."
        ),
    }
