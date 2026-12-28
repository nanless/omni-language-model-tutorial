"""G31 (Ch22): Content-Hashed Prefix Caching, PagedAttention Page-Table Pool,
Async Chunked Prefill Scheduling, 5-Step Barge-In Rollback & 24L 3:1 Hybrid DeltaNet
8-Snapshot Byte Ledger.

Demonstrates the complete Voice Agent serving memory & rollback stack:
1. ``PagedPrefixKVCache``:
   - Chains SHA-256 content hashes over `(parent_hash, modality, payload_bytes)` so
     identical audio/text prefixes share physical KV pages via reference counting,
     while distinct audio chunks in the same logical slot NEVER collide or crosstalk.
   - Strict refcount tracking guarantees zero page leaks after rollback & session release.
2. ``chunked_prefill_schedule``:
   - Splits long prefills into bounded token chunks interleaved with active decode
     requests within a per-step token budget so decode inter-token latency stays flat.
3. ``deltanet_snapshot_rollback``:
   - Executes the 5-step barge-in rollback protocol:
     (1) halt decode at interrupt boundary ``t_target``,
     (2) truncate Transformer KV page table & release refcounts,
     (3) select nearest DeltaNet snapshot ``t_snap <= t_target``,
     (4) restore ``S_{t_snap}`` and replay only ``t_snap+1 .. t_target``,
     (5) drop stale post-``t_target`` snapshots and verify exact parity (``< 1e-12``)
     against full from-scratch recomputation.
4. ``deltanet_snapshot_bytes``:
   - Exact byte accounting for 24 DeltaNet layers in a 32L ``3:1`` hybrid backbone
     (24 DeltaNet + 8 Full GQA), 8 snapshots/session:
     ``0.5 MiB/layer * 24 layers * 8 snapshots = 96 MiB/session`` ->
     32 concurrent sessions = ``3,072 MiB = 3.00 GiB``.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence
import numpy as np


MIB = 1024 ** 2
GIB = 1024 ** 3


def compute_block_content_hash(
    parent_hash: str,
    payload: bytes | np.ndarray | Sequence[int],
    *,
    modality: str = "audio",
) -> str:
    """Compute chained SHA-256 content hash preventing cross-modality/cross-audio crosstalk."""
    h = hashlib.sha256()
    h.update(parent_hash.encode("utf-8"))
    h.update(b"|")
    h.update(modality.encode("utf-8"))
    h.update(b"|")
    if isinstance(payload, (bytes, bytearray)):
        h.update(bytes(payload))
    elif isinstance(payload, np.ndarray):
        h.update(str(payload.dtype).encode("utf-8"))
        h.update(str(payload.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(payload).tobytes())
    else:
        arr = np.asarray(payload, dtype=np.int64)
        h.update(arr.tobytes())
    return h.hexdigest()


class PagedPrefixKVCache:
    """Physical page-pool PagedAttention allocator with SHA-256 content-hashed prefix sharing."""

    def __init__(self, num_pages: int = 64, block_tokens: int = 16) -> None:
        if num_pages < 1 or block_tokens < 1:
            raise ValueError("num_pages and block_tokens must be >= 1")
        self.num_pages = int(num_pages)
        self.block_tokens = int(block_tokens)
        self._free_pages: list[int] = list(range(num_pages - 1, -1, -1))
        self._refcounts: dict[int, int] = {}
        self._hash_to_page: dict[str, int] = {}
        self._page_to_hash: dict[int, str] = {}
        self._page_payload_digest: dict[int, str] = {}
        self._sessions: dict[str, list[int]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def allocate_sequence(
        self,
        session_id: str,
        blocks: Sequence[tuple[str, bytes | np.ndarray | Sequence[int]]],
    ) -> dict[str, object]:
        """Map logical ``(modality, payload)`` blocks to physical pages with prefix sharing."""
        if session_id in self._sessions:
            raise ValueError(f"session {session_id!r} already exists")
        page_table: list[int] = []
        hashes: list[str] = []
        hits = 0
        misses = 0
        parent_hash = "ROOT"

        for modality, payload in blocks:
            blk_hash = compute_block_content_hash(parent_hash, payload, modality=modality)
            hashes.append(blk_hash)
            if blk_hash in self._hash_to_page:
                pid = self._hash_to_page[blk_hash]
                self._refcounts[pid] += 1
                self.cache_hits += 1
                hits += 1
            else:
                if not self._free_pages:
                    # Roll back partial allocation for atomicity before raising.
                    for allocated_pid in page_table:
                        self._dec_ref(allocated_pid)
                    raise MemoryError("PagedPrefixKVCache out of physical pages")
                pid = self._free_pages.pop()
                self._refcounts[pid] = 1
                self._hash_to_page[blk_hash] = pid
                self._page_to_hash[pid] = blk_hash
                self._page_payload_digest[pid] = blk_hash
                self.cache_misses += 1
                misses += 1
            page_table.append(pid)
            parent_hash = blk_hash

        self._sessions[session_id] = page_table
        return {
            "session_id": session_id,
            "page_table": list(page_table),
            "block_hashes": hashes,
            "hits": hits,
            "misses": misses,
        }

    def _dec_ref(self, pid: int) -> None:
        rc = self._refcounts[pid] - 1
        if rc > 0:
            self._refcounts[pid] = rc
        else:
            del self._refcounts[pid]
            blk_hash = self._page_to_hash.pop(pid)
            self._hash_to_page.pop(blk_hash, None)
            self._page_payload_digest.pop(pid, None)
            self._free_pages.append(pid)

    def truncate_session(self, session_id: str, keep_blocks: int) -> int:
        """Truncate a session's page table to ``keep_blocks`` (e.g. on barge-in rollback)."""
        if session_id not in self._sessions:
            raise KeyError(f"unknown session {session_id!r}")
        if keep_blocks < 0:
            raise ValueError("keep_blocks must be >= 0")
        table = self._sessions[session_id]
        if keep_blocks >= len(table):
            return 0
        dropped = table[keep_blocks:]
        self._sessions[session_id] = table[:keep_blocks]
        for pid in dropped:
            self._dec_ref(pid)
        return len(dropped)

    def release_session(self, session_id: str) -> int:
        """Release all pages held by ``session_id`` and return count of decremented entries."""
        if session_id not in self._sessions:
            raise KeyError(f"unknown session {session_id!r}")
        table = self._sessions.pop(session_id)
        for pid in table:
            self._dec_ref(pid)
        return len(table)

    def page_table(self, session_id: str) -> list[int]:
        return list(self._sessions[session_id])

    def refcount(self, page_id: int) -> int:
        return int(self._refcounts.get(page_id, 0))

    def stats(self) -> dict[str, int]:
        return {
            "num_pages": self.num_pages,
            "free_pages": len(self._free_pages),
            "allocated_pages": len(self._refcounts),
            "refcount_sum": int(sum(self._refcounts.values())),
            "active_sessions": len(self._sessions),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


@dataclass
class PrefillDecodeRequest:
    """Request descriptor for async Chunked Prefill + Decode mixed scheduling."""
    req_id: str
    prompt_tokens: int
    decode_tokens: int
    arrival_step: int = 0


def chunked_prefill_schedule(
    requests: Sequence[PrefillDecodeRequest | dict[str, object]],
    *,
    token_budget_per_step: int = 64,
    max_prefill_chunk: int = 48,
) -> dict[str, object]:
    """Simulate decode-prioritized async Chunked Prefill mixed scheduling.

    At each serving step:
    1. Active decode requests each consume 1 token first (protecting decode ITL).
    2. Remaining step token budget (capped by ``max_prefill_chunk`` per request)
       feeds waiting prefill chunks asynchronously without stalling ongoing decodes.
    """
    if token_budget_per_step < 1 or max_prefill_chunk < 1:
        raise ValueError("token_budget_per_step and max_prefill_chunk must be >= 1")

    state: list[dict[str, int | str | None]] = []
    for req in requests:
        if isinstance(req, PrefillDecodeRequest):
            rid, p_tok, d_tok, arr = req.req_id, req.prompt_tokens, req.decode_tokens, req.arrival_step
        else:
            rid = str(req["req_id"])
            p_tok = int(req["prompt_tokens"])
            d_tok = int(req["decode_tokens"])
            arr = int(req.get("arrival_step", 0))
        state.append(
            {
                "req_id": rid,
                "prefill_rem": p_tok,
                "decode_rem": d_tok,
                "arrival_step": arr,
                "first_decode_step": None,
                "finish_step": None,
                "decode_steps": [],
            }
        )

    timeline: list[dict[str, object]] = []
    step = 0
    max_steps = 10000
    while step < max_steps:
        active = [
            r for r in state
            if int(r["arrival_step"]) <= step and (int(r["prefill_rem"]) > 0 or int(r["decode_rem"]) > 0)
        ]
        pending_future = [r for r in state if int(r["arrival_step"]) > step]
        if not active and not pending_future:
            break

        budget = token_budget_per_step
        step_decodes: list[str] = []
        step_prefills: list[tuple[str, int]] = []

        # 1. Decode priority pass (1 token per ready decode request).
        for r in active:
            if int(r["prefill_rem"]) == 0 and int(r["decode_rem"]) > 0 and budget >= 1:
                r["decode_rem"] = int(r["decode_rem"]) - 1
                budget -= 1
                step_decodes.append(str(r["req_id"]))
                r["decode_steps"].append(step)  # type: ignore[union-attr]
                if r["first_decode_step"] is None:
                    r["first_decode_step"] = step
                if int(r["decode_rem"]) == 0:
                    r["finish_step"] = step

        # 2. Async Chunked Prefill pass using remaining budget.
        for r in active:
            if int(r["prefill_rem"]) > 0 and budget > 0:
                chunk = min(int(r["prefill_rem"]), max_prefill_chunk, budget)
                r["prefill_rem"] = int(r["prefill_rem"]) - chunk
                budget -= chunk
                step_prefills.append((str(r["req_id"]), int(chunk)))
                if int(r["prefill_rem"]) == 0 and int(r["decode_rem"]) == 0:
                    r["finish_step"] = step

        if active:
            timeline.append(
                {
                    "step": step,
                    "decodes": step_decodes,
                    "prefill_chunks": step_prefills,
                    "tokens_used": token_budget_per_step - budget,
                }
            )
        step += 1

    max_decode_gap = 0
    for r in state:
        dsteps = r["decode_steps"]
        if len(dsteps) >= 2:  # type: ignore[arg-type]
            gaps = np.diff(np.asarray(dsteps, dtype=np.int64))
            max_decode_gap = max(max_decode_gap, int(np.max(gaps)))

    mixed_steps = sum(1 for row in timeline if row["decodes"] and row["prefill_chunks"])
    return {
        "total_steps": len(timeline),
        "mixed_prefill_decode_steps": int(mixed_steps),
        "max_decode_step_gap": int(max_decode_gap),
        "all_completed": all(int(r["prefill_rem"]) == 0 and int(r["decode_rem"]) == 0 for r in state),
        "timeline": timeline,
    }


def _deltanet_step(
    state: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    q_t: np.ndarray,
    alpha_t: float,
    beta_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-step Gated DeltaNet recurrence: S_t = alpha_t * S_{t-1} (I - beta_t k k^T) + beta_t v k^T."""
    old_val = state @ k_t
    s_next = alpha_t * (state - beta_t * np.outer(old_val, k_t)) + beta_t * np.outer(v_t, k_t)
    o_t = s_next @ q_t
    return s_next, o_t


def deltanet_snapshot_rollback(
    keys: np.ndarray,
    values: np.ndarray,
    queries: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    *,
    rollback_to_step: int,
    snapshot_stride: int = 4,
    max_snapshots: int = 8,
) -> dict[str, object]:
    """Execute 5-step barge-in rollback on a Gated DeltaNet recurrent state with periodic snapshots.

    Runs forward across ``T`` tokens saving a ring buffer of up to ``max_snapshots``
    states every ``snapshot_stride`` steps, then rolls back to ``rollback_to_step``
    (inclusive 1-indexed token count in ``[1, T]``) and verifies exact parity
    against full from-scratch recomputation (``< 1e-12``).
    """
    k_arr = np.asarray(keys, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    q_arr = np.asarray(queries, dtype=np.float64)
    a_arr = np.asarray(alphas, dtype=np.float64)
    b_arr = np.asarray(betas, dtype=np.float64)

    t_total, d_k = k_arr.shape
    d_v = v_arr.shape[1]
    if not (1 <= rollback_to_step <= t_total):
        raise ValueError(f"rollback_to_step must lie in [1, {t_total}]")
    if snapshot_stride < 1 or max_snapshots < 1:
        raise ValueError("snapshot_stride and max_snapshots must be >= 1")

    # Forward pass collecting periodic snapshots (ring buffer capped at max_snapshots).
    state = np.zeros((d_v, d_k), dtype=np.float64)
    snapshots: list[tuple[int, np.ndarray]] = [(0, state.copy())]
    for t in range(1, t_total + 1):
        state, _ = _deltanet_step(
            state, k_arr[t - 1], v_arr[t - 1], q_arr[t - 1], float(a_arr[t - 1]), float(b_arr[t - 1])
        )
        if t % snapshot_stride == 0:
            snapshots.append((t, state.copy()))
            if len(snapshots) > max_snapshots:
                snapshots.pop(0)

    # 5-step barge-in rollback protocol:
    # Step 1: Halt decode & lock interrupt boundary rollback_to_step
    # Step 2: (Caller/KV pool) Truncate full-attention KV page table at rollback_to_step
    # Step 3: Select nearest DeltaNet snapshot with t_snap <= rollback_to_step
    eligible = [(t_s, snap) for (t_s, snap) in snapshots if t_s <= rollback_to_step]
    if eligible:
        snap_step, snap_state = eligible[-1]
        restored = snap_state.copy()
    else:
        snap_step = 0
        restored = np.zeros((d_v, d_k), dtype=np.float64)

    # Step 4: Replay only residual tokens snap_step+1 .. rollback_to_step
    replayed_out = np.zeros(d_v, dtype=np.float64)
    replay_steps = rollback_to_step - snap_step
    for t in range(snap_step + 1, rollback_to_step + 1):
        restored, replayed_out = _deltanet_step(
            restored, k_arr[t - 1], v_arr[t - 1], q_arr[t - 1], float(a_arr[t - 1]), float(b_arr[t - 1])
        )
    if replay_steps == 0:
        replayed_out = restored @ q_arr[rollback_to_step - 1]

    # Step 5: Evict stale post-rollback snapshots
    kept_snapshots = [(t_s, s) for (t_s, s) in snapshots if t_s <= rollback_to_step]

    # Independent from-scratch full recomputation reference for exactness check.
    ref_state = np.zeros((d_v, d_k), dtype=np.float64)
    ref_out = np.zeros(d_v, dtype=np.float64)
    for t in range(1, rollback_to_step + 1):
        ref_state, ref_out = _deltanet_step(
            ref_state, k_arr[t - 1], v_arr[t - 1], q_arr[t - 1], float(a_arr[t - 1]), float(b_arr[t - 1])
        )

    state_max_err = float(np.max(np.abs(restored - ref_state)))
    output_max_err = float(np.max(np.abs(replayed_out - ref_out)))

    return {
        "rollback_steps_protocol": [
            "1_halt_decode_mark_boundary",
            "2_truncate_kv_page_table",
            "3_select_nearest_deltanet_snapshot",
            "4_replay_residual_tokens",
            "5_evict_stale_snapshots_resume",
        ],
        "t_total": int(t_total),
        "rollback_to_step": int(rollback_to_step),
        "snapshot_restored_step": int(snap_step),
        "replay_steps": int(replay_steps),
        "saved_recompute_steps": int(rollback_to_step - replay_steps),
        "kept_snapshot_count": len(kept_snapshots),
        "state_max_err": state_max_err,
        "output_max_err": output_max_err,
        "restored_state": restored,
    }


def deltanet_snapshot_bytes(
    *,
    n_deltanet_layers: int = 24,
    n_heads: int = 16,
    d_k: int = 128,
    d_v: int = 128,
    bytes_per_elem: int = 2,
    n_snapshots: int = 8,
    n_sessions: int = 32,
) -> dict[str, int | float]:
    """Exact byte ledger for hybrid 3:1 Gated DeltaNet periodic rollback snapshots.

    Default 32L ``3:1`` hybrid model (24 DeltaNet layers + 8 Full GQA layers):
    - Per DeltaNet layer: ``16 * 128 * 128 * 2 B = 524,288 B = 0.5 MiB``
      (equivalently ``8 heads * 128 * 128 * FP32 (4 B) = 0.5 MiB``).
    - Per snapshot (24L): ``12.0 MiB``.
    - Per session (8 snapshots): ``96.0 MiB``.
    - 32 concurrent sessions: ``3,072 MiB = 3.00 GiB``.
    """
    if min(n_deltanet_layers, n_heads, d_k, d_v, bytes_per_elem, n_snapshots, n_sessions) < 1:
        raise ValueError("all dimensions and counts must be >= 1")

    bytes_per_layer = n_heads * d_k * d_v * bytes_per_elem
    bytes_per_snapshot = n_deltanet_layers * bytes_per_layer
    bytes_per_session = n_snapshots * bytes_per_snapshot
    total_bytes = n_sessions * bytes_per_session

    return {
        "n_deltanet_layers": int(n_deltanet_layers),
        "n_snapshots": int(n_snapshots),
        "n_sessions": int(n_sessions),
        "bytes_per_layer": int(bytes_per_layer),
        "bytes_per_snapshot": int(bytes_per_snapshot),
        "bytes_per_session": int(bytes_per_session),
        "mib_per_session": float(bytes_per_session) / float(MIB),
        "total_bytes": int(total_bytes),
        "total_mib": float(total_bytes) / float(MIB),
        "total_gib": float(total_bytes) / float(GIB),
    }


def run_demo() -> dict[str, object]:
    """Run G31 prefix-cache anti-crosstalk, chunked prefill, 5-step rollback & byte ledger demo."""
    # 1. Content-hashed prefix caching: shared system prompt + distinct user audio blocks
    cache = PagedPrefixKVCache(num_pages=32, block_tokens=16)
    sys_prompt = ("text", b"You are a concise voice assistant.")
    audio_u1 = ("audio", np.array([10, 20, 30, 40], dtype=np.int16))
    audio_u2 = ("audio", np.array([10, 20, 30, 99], dtype=np.int16))

    s1 = cache.allocate_sequence("sess_1", [sys_prompt, audio_u1])
    s2 = cache.allocate_sequence("sess_2", [sys_prompt, audio_u2])
    shared_sys_page = s1["page_table"][0] == s2["page_table"][0]
    distinct_audio_pages = s1["page_table"][1] != s2["page_table"][1]
    sys_page_refcount = cache.refcount(s1["page_table"][0])

    # Truncate sess_1 (simulate barge-in dropping audio block) then release both sessions
    cache.truncate_session("sess_1", keep_blocks=1)
    cache.release_session("sess_1")
    cache.release_session("sess_2")
    final_stats = cache.stats()

    # 2. Async Chunked Prefill mixed with ongoing decode
    sched = chunked_prefill_schedule(
        [
            PrefillDecodeRequest("decode_live", prompt_tokens=16, decode_tokens=8, arrival_step=0),
            PrefillDecodeRequest("long_audio_prefill", prompt_tokens=192, decode_tokens=4, arrival_step=2),
        ],
        token_budget_per_step=64,
        max_prefill_chunk=48,
    )

    # 3. 5-step barge-in rollback on DeltaNet (T=24 -> rollback to step 19)
    rng = np.random.default_rng(31)
    t_total, d_k, d_v = 24, 8, 8
    keys = rng.normal(0.0, 1.0, size=(t_total, d_k))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    values = rng.normal(0.0, 1.0, size=(t_total, d_v))
    queries = rng.normal(0.0, 1.0, size=(t_total, d_k))
    alphas = rng.uniform(0.85, 0.99, size=t_total)
    betas = rng.uniform(0.2, 0.8, size=t_total)

    rb = deltanet_snapshot_rollback(
        keys,
        values,
        queries,
        alphas,
        betas,
        rollback_to_step=19,
        snapshot_stride=4,
        max_snapshots=8,
    )

    # 4. 24L 3:1 hybrid DeltaNet 8-snapshot byte ledger
    ledger = deltanet_snapshot_bytes(
        n_deltanet_layers=24,
        n_heads=16,
        d_k=128,
        d_v=128,
        bytes_per_elem=2,
        n_snapshots=8,
        n_sessions=32,
    )

    return {
        "kernel_id": "G31",
        "prefix_cache": {
            "shared_system_prompt_page": bool(shared_sys_page),
            "distinct_audio_pages_no_crosstalk": bool(distinct_audio_pages),
            "peak_shared_refcount": int(sys_page_refcount),
            "zero_leak_after_release": bool(
                final_stats["allocated_pages"] == 0
                and final_stats["refcount_sum"] == 0
                and final_stats["free_pages"] == final_stats["num_pages"]
            ),
        },
        "chunked_prefill": {
            "total_steps": int(sched["total_steps"]),
            "mixed_prefill_decode_steps": int(sched["mixed_prefill_decode_steps"]),
            "max_decode_step_gap": int(sched["max_decode_step_gap"]),
            "all_completed": bool(sched["all_completed"]),
        },
        "deltanet_rollback": {
            "t_total": int(rb["t_total"]),
            "rollback_to_step": int(rb["rollback_to_step"]),
            "snapshot_restored_step": int(rb["snapshot_restored_step"]),
            "replay_steps": int(rb["replay_steps"]),
            "state_max_err": float(rb["state_max_err"]),
            "output_max_err": float(rb["output_max_err"]),
        },
        "deltanet_byte_ledger": {
            "mib_per_session": float(ledger["mib_per_session"]),
            "total_gib_32_sessions": float(ledger["total_gib"]),
        },
    }


__all__ = [
    "GIB",
    "MIB",
    "PagedPrefixKVCache",
    "PrefillDecodeRequest",
    "chunked_prefill_schedule",
    "compute_block_content_hash",
    "deltanet_snapshot_bytes",
    "deltanet_snapshot_rollback",
    "run_demo",
]
